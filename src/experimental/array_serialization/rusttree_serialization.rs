//! Frontend contracts for `jax/experimental/array_serialization/pytree_serialization.py`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub use super::SerializationMetadata;
use super::tensorstore_impl::is_tensorstore_spec_leaf;

pub const RUSTTREEDEF_FILE: &str = "pytreedef.json";
pub const ARCHIVE_NAME: &str = "archive.zip";
pub const ARRAY_STORE_DIRNAME: &str = "array_store";
pub const MAX_PATH_LENGTH: usize = 4096;
const REMOTE_URL_PREFIXES: [&str; 2] = ["gs://", "s3://"];

pub fn is_array_like(leaf: &Value) -> bool {
    leaf.as_object()
        .is_some_and(|object| object.contains_key("shape") && object.contains_key("dtype"))
}

pub fn leaf_to_desc(leaf: &Value) -> String {
    if leaf.is_null() {
        return "null".to_owned();
    }
    if let Some(object) = leaf.as_object()
        && let (Some(dtype), Some(shape)) = (object.get("dtype"), object.get("shape"))
    {
        let dtype = dtype.as_str().unwrap_or("unknown");
        let shape = shape
            .as_array()
            .map(|shape| {
                shape
                    .iter()
                    .map(|dimension| dimension.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        return format!("Array({dtype}[{shape}])");
    }
    leaf_type_name(leaf).to_owned()
}

pub fn desc_to_leaf(description: &str) -> Result<Value, String> {
    let Some(rest) = description.strip_prefix("Array(") else {
        return Ok(Value::String(description.to_owned()));
    };
    let Some((dtype, after_dtype)) = rest.split_once('[') else {
        return Ok(Value::String(description.to_owned()));
    };
    if dtype.is_empty()
        || !dtype
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Ok(Value::String(description.to_owned()));
    }
    let Some((shape_str, after_bracket)) = after_dtype.split_once(']') else {
        return Ok(Value::String(description.to_owned()));
    };
    if !after_bracket.starts_with(')')
        || !shape_str
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b',' || b == b' ')
    {
        return Ok(Value::String(description.to_owned()));
    }
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(str::trim)
        .filter(|dimension| !dimension.is_empty())
        .map(|dimension| dimension.parse::<usize>().expect("digits validated"))
        .collect();
    Ok(json!({"dtype": dtype, "shape": shape}))
}

fn leaf_type_name(leaf: &Value) -> &str {
    match leaf {
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
        Value::Null => "NoneType",
    }
}

pub fn is_remote_path(path: &str) -> bool {
    // Truncate e.g. `gs://` -> `gs:/` because Path collapses `//`.
    REMOTE_URL_PREFIXES
        .iter()
        .any(|prefix| path.starts_with(&prefix[..prefix.len() - 1]))
}

pub fn normalize_path(path: &str) -> PathBuf {
    if is_remote_path(path) {
        return PathBuf::from(path);
    }
    let path = Path::new(path);
    if let Ok(resolved) = std::fs::canonicalize(path) {
        return resolved;
    }
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

pub fn validate_save_leaves(leaves: &[Value]) -> Result<(), String> {
    if let Some(leaf) = leaves
        .iter()
        .find(|leaf| !leaf.is_null() && !is_array_like(leaf))
    {
        return Err(format!(
            "For serialization, all leaves must be either None or jax.Array-like objects: {leaf}"
        ));
    }
    Ok(())
}

pub fn validate_destination(
    root: &str,
    existing_entries: &[&str],
    overwrite: bool,
) -> Result<(), String> {
    if overwrite {
        let allowed = [RUSTTREEDEF_FILE, ARCHIVE_NAME, ARRAY_STORE_DIRNAME];
        let extras = existing_entries
            .iter()
            .filter(|entry| !allowed.contains(entry))
            .copied()
            .collect::<Vec<_>>();
        if !extras.is_empty() {
            return Err(format!(
                "Refusing to work on a directory that is not a previous checkpoint. Unrecognized paths: {extras:?}. Remove them manually if you're sure you want to use {root} as the checkpoint directory."
            ));
        }
    } else if !existing_entries.is_empty() {
        return Err(format!(
            "Files already exist at path: `{root}`, but you specified `overwrite=false`"
        ));
    }
    Ok(())
}

pub fn validate_remote_path_length(path: &str, multiprocess: bool) -> Result<(), String> {
    if multiprocess && path.len() > MAX_PATH_LENGTH {
        return Err(format!(
            "Path exceeds maximum length of {MAX_PATH_LENGTH} in multiprocess case."
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerializationPlan {
    pub directory: PathBuf,
    pub overwrite: bool,
    pub array_leaf_ids: Vec<usize>,
}

pub fn build_save_plan(
    leaves: &[Value],
    directory: &str,
    overwrite: bool,
) -> Result<SerializationPlan, String> {
    validate_save_leaves(leaves)?;
    let array_leaf_ids = leaves
        .iter()
        .enumerate()
        .filter_map(|(index, leaf)| is_array_like(leaf).then_some(index))
        .collect();
    Ok(SerializationPlan {
        directory: normalize_path(directory),
        overwrite,
        array_leaf_ids,
    })
}

pub fn validate_tensorstore_tree(specs: &[Value]) -> Result<(), String> {
    if specs.iter().any(|spec| !is_tensorstore_spec_leaf(spec) && !spec.is_null()) {
        return Err("TensorStore specs must be None or TensorStore spec objects".to_owned());
    }
    Ok(())
}
