//! Front-end TensorStore contracts from
//! `jax/experimental/array_serialization/tensorstore_impl.py`.

use serde_json::{json, Map, Value};

pub const TENSORSTORE_BACKEND: &str = "rust-native";
pub const DEFAULT_BASE_DRIVER: &str = "file";
pub const FILE_SIZE_TARGET: usize = 2 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LimitInFlightBytes {
    max_bytes: usize,
    available_bytes: usize,
}

impl LimitInFlightBytes {
    pub fn new(limit: usize) -> Self {
        Self { max_bytes: limit, available_bytes: limit }
    }

    pub fn acquire(&mut self, requested: usize) -> Result<(), String> {
        if requested > self.max_bytes {
            let used = self.max_bytes - self.available_bytes;
            self.max_bytes = requested;
            self.available_bytes = self.max_bytes - used;
        }
        if requested > self.available_bytes {
            return Err(format!(
                "requested {requested} bytes exceeds available TensorStore scratch memory {}",
                self.available_bytes
            ));
        }
        self.available_bytes -= requested;
        Ok(())
    }

    pub fn release(&mut self, released: usize) -> Result<(), String> {
        let next = self
            .available_bytes
            .checked_add(released)
            .ok_or_else(|| "TensorStore scratch memory counter overflowed".to_owned())?;
        if next > self.max_bytes {
            return Err("released more TensorStore scratch memory than acquired".to_owned());
        }
        self.available_bytes = next;
        Ok(())
    }

    pub fn available_bytes(&self) -> usize {
        self.available_bytes
    }
}

/// Whether a value can be treated as a TensorStore spec leaf by the RustTree
/// helpers.
pub fn is_tensorstore_spec_leaf(leaf: &Value) -> bool {
    leaf.is_null()
        || leaf
            .as_object()
            .is_some_and(|object| object.contains_key("driver") || object.contains_key("kvstore"))
}

pub fn spec_has_metadata(tree: &Value) -> bool {
    match tree {
        Value::Object(object) => {
            object.contains_key("metadata") || object.values().any(spec_has_metadata)
        }
        Value::Array(values) => values.iter().any(spec_has_metadata),
        _ => false,
    }
}

pub fn verify_tensorstore_spec(
    spec: &Value,
    shape: Option<&[usize]>,
    dtype: Option<&str>,
    expected_path: &str,
    ocdbt: bool,
    check_metadata: bool,
) -> Result<(), String> {
    let object = spec
        .as_object()
        .ok_or_else(|| format!("Expected TensorStore spec object, got {spec:?}"))?;
    if ocdbt
        && object
            .get("kvstore")
            .and_then(Value::as_object)
            .and_then(|kv| kv.get("driver"))
            != Some(&Value::String("ocdbt".to_owned()))
    {
        return Err(format!("Expected ocdbt driver, got spec={spec:?}"));
    }
    if check_metadata {
        let Some(metadata) = object.get("metadata").and_then(Value::as_object) else {
            return Err("Array is required for metadata verification.".to_owned());
        };
        if let (Some(dtype), Some(actual)) = (
            dtype,
            metadata.get("data_type").and_then(Value::as_str),
        ) && actual != dtype
        {
            return Err(format!("Provided dtype ({actual}) doesn't match ({dtype})"));
        }
        if let (Some(shape), Some(actual)) = (
            shape,
            metadata.get("shape").and_then(Value::as_array),
        ) {
            let actual = actual
                .iter()
                .filter_map(Value::as_u64)
                .map(|dimension| dimension as usize)
                .collect::<Vec<_>>();
            if actual != shape {
                return Err(format!(
                    "Provided shape ({actual:?}) doesn't match ({shape:?})"
                ));
            }
        }
        if let (Some(shape), Some(chunk)) = (
            shape,
            metadata
                .get("chunk_grid")
                .and_then(|grid| grid.get("configuration"))
                .and_then(|config| config.get("chunk_shape"))
                .and_then(Value::as_array),
        ) {
            let chunk = chunk
                .iter()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect::<Vec<_>>();
            if chunk.len() == shape.len()
                && shape.iter().zip(&chunk).any(|(&dimension, &chunk)| {
                    chunk == 0 || dimension % chunk != 0
                })
            {
                return Err(format!(
                    "Provided chunk shape {chunk:?} does not divide the local shape of the array {shape:?}"
                ));
            }
        }
    }
    let kvstore = object.get("kvstore").and_then(Value::as_object);
    let path = if ocdbt {
        kvstore
            .and_then(|kv| kv.get("base"))
            .and_then(Value::as_object)
            .and_then(|base| base.get("path"))
    } else {
        kvstore.and_then(|kv| kv.get("path"))
    }
    .and_then(Value::as_str)
    .ok_or_else(|| "TensorStore spec is missing its kvstore path".to_owned())?;
    if path != expected_path {
        return Err(format!(
            "Provided path={expected_path} does not match the spec path: {kvstore:?}"
        ));
    }
    Ok(())
}

/// Prime factors in ascending order, retaining multiplicity.
pub fn prime_factors(mut value: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    while value > 1 && value % 2 == 0 {
        factors.push(2);
        value /= 2;
    }
    let mut divisor = 3;
    while divisor <= value / divisor {
        while value % divisor == 0 {
            factors.push(divisor);
            value /= divisor;
        }
        divisor += 2;
    }
    if value > 1 {
        factors.push(value);
    }
    factors
}

/// Compute a chunk that divides every non-empty local axis and stays close to
/// the TensorStore file-size target.
pub fn compute_chunk_shape(
    local_shape: &[usize],
    item_size: usize,
    file_size_target: usize,
) -> Result<Vec<usize>, &'static str> {
    if local_shape.iter().any(|&size| size == 0) {
        return Ok(local_shape.iter().map(|&size| size.max(1)).collect());
    }
    let total_elements = local_shape
        .iter()
        .try_fold(1_u128, |total, &size| total.checked_mul(size as u128));
    let Some(total_elements) = total_elements else {
        return Err("TensorStore local shape overflows element count");
    };
    let Some(mut chunk_size) = total_elements.checked_mul(item_size as u128) else {
        return Err("TensorStore local shape overflows byte count");
    };
    let target = file_size_target as u128;
    let mut chunk_shape = local_shape.to_vec();
    let mut axis_factors: Vec<Vec<usize>> = local_shape
        .iter()
        .map(|&size| prime_factors(size))
        .collect();

    while chunk_size.saturating_mul(10) > target.saturating_mul(11) {
        let mut chosen_axis = None;
        let mut chosen_divisor = usize::MAX;
        for (axis, factors) in axis_factors.iter().enumerate() {
            if let Some(&divisor) = factors.first() {
                if divisor < chosen_divisor {
                    chosen_axis = Some(axis);
                    chosen_divisor = divisor;
                }
            }
        }
        let Some(axis) = chosen_axis else {
            break;
        };
        axis_factors[axis].remove(0);
        chunk_shape[axis] /= chosen_divisor;
        chunk_size /= chosen_divisor as u128;
    }
    Ok(chunk_shape)
}

/// Produce the metadata object accepted by the zarr and zarr3 TensorStore
/// drivers.
pub fn get_tensorstore_metadata(
    global_shape: &[usize],
    local_shape: &[usize],
    dtype: &str,
    is_remote: bool,
    file_size_target: usize,
    driver: &str,
    item_size: usize,
) -> Result<Value, String> {
    match driver {
        "zarr3" => Ok(json!({
            "codecs": if is_remote { json!([{ "name": "zstd" }]) } else { json!([]) },
            "shape": global_shape,
            "data_type": dtype,
            "chunk_grid": {
                "name": "regular",
                "configuration": {
                    "chunk_shape": compute_chunk_shape(local_shape, item_size, file_size_target)
                        .map_err(str::to_owned)?
                }
            }
        })),
        "zarr" => Ok(json!({
            "compressor": { "id": "zstd" },
            "shape": global_shape,
            "chunks": local_shape.iter().map(|&size| size.max(1)).collect::<Vec<_>>()
        })),
        other => Err(format!("Unsupported driver: {other}")),
    }
}

/// Merge two nested TensorStore specs; values from `dict2` take precedence,
/// while the nested `kvstore` maps are merged instead of replaced.
pub fn merge_nested_ts_specs(dict1: &Value, dict2: Option<&Value>) -> Result<Value, &'static str> {
    let Some(first) = dict1.as_object() else {
        return Err("TensorStore spec must be a JSON object");
    };
    let Some(second) = dict2 else {
        return Ok(dict1.clone());
    };
    let Some(second) = second.as_object() else {
        return Err("TensorStore spec must be a JSON object");
    };
    let mut kvstore = match first.get("kvstore") {
        None => Map::new(),
        Some(Value::Object(value)) => value.clone(),
        Some(_) => return Err("TensorStore kvstore must be a JSON object"),
    };
    if let Some(value) = second.get("kvstore") {
        let Value::Object(value) = value else {
            return Err("TensorStore kvstore must be a JSON object");
        };
        kvstore.extend(value.clone());
    }
    let mut merged = first.clone();
    merged.extend(second.clone());
    merged.insert("kvstore".to_owned(), Value::Object(kvstore));
    Ok(Value::Object(merged))
}

fn remote_kvstore(path: &str, scheme: &str, driver: &str) -> Result<Value, String> {
    let prefix = format!("{scheme}://");
    let Some(rest) = path.strip_prefix(&prefix) else {
        return Err(format!(
            "The ckpt_path should contain the bucket name and the file path inside the bucket. Got: {path}"
        ));
    };
    let Some((bucket, object_path)) = rest.split_once('/') else {
        return Err(format!(
            "The ckpt_path should contain the bucket name and the file path inside the bucket. Got: {path}"
        ));
    };
    Ok(json!({"driver": driver, "bucket": bucket, "path": object_path}))
}

pub fn get_kvstore_for_gcs(path: &str) -> Result<Value, String> {
    remote_kvstore(path, "gs", "gcs")
}

pub fn get_kvstore_for_s3(path: &str) -> Result<Value, String> {
    remote_kvstore(path, "s3", "s3")
}

fn normalize_path(path: &str) -> String {
    let trimmed = path.trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        path.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn split_parent_and_name(path: &str) -> Option<(&str, &str)> {
    let separator = path.rfind('/').or_else(|| path.rfind('\\'))?;
    Some((&path[..separator], &path[separator + 1..]))
}

fn is_absolute_path(path: &str) -> bool {
    path.starts_with('/')
        || path.starts_with('\\')
        || (path.as_bytes().get(1) == Some(&b':')
            && path
                .as_bytes()
                .get(2)
                .is_some_and(|byte| *byte == b'/' || *byte == b'\\'))
}

/// Build the front-end TensorStore spec for a checkpoint path.
pub fn get_tensorstore_spec(
    checkpoint_path: &str,
    ocdbt: bool,
    process_index: Option<usize>,
    metadata: Option<Value>,
    driver: &str,
) -> Result<Value, String> {
    let mut path = normalize_path(checkpoint_path);
    if let Some(process_index) = process_index {
        let Some((parent, name)) =
            split_parent_and_name(&path).map(|(parent, name)| (parent.to_owned(), name.to_owned()))
        else {
            return Err(format!(
                "Checkpoint path should have a file name. Got {path}"
            ));
        };
        path = format!("{parent}/process_{process_index}/{name}");
    }
    let is_gcs = path.starts_with("gs://");
    let is_s3 = path.starts_with("s3://");
    let mut entry_key = None;
    let base_path = if ocdbt {
        let original = path.clone();
        let Some((parent, name)) = split_parent_and_name(&path) else {
            return Err(format!(
                "Using OCDBT requires the bucket name, the directory name and the array name, your path is: {original}"
            ));
        };
        if !is_gcs && !is_s3 && !is_absolute_path(parent) {
            return Err(format!("Checkpoint path should be absolute. Got {parent}"));
        }
        entry_key = Some(name.to_owned());
        parent.to_owned()
    } else {
        path.clone()
    };
    let base = if is_gcs {
        get_kvstore_for_gcs(&base_path)?
    } else if is_s3 {
        get_kvstore_for_s3(&base_path)?
    } else {
        json!({"driver": DEFAULT_BASE_DRIVER, "path": base_path})
    };
    let kvstore = if ocdbt {
        json!({"driver": "ocdbt", "base": base, "path": entry_key.expect("OCDBT entry key")})
    } else {
        base
    };
    let mut spec = Map::from_iter([
        ("driver".to_owned(), Value::String(driver.to_owned())),
        ("kvstore".to_owned(), kvstore),
    ]);
    if let Some(metadata) = metadata {
        spec.insert("metadata".to_owned(), metadata);
    }
    Ok(Value::Object(spec))
}
