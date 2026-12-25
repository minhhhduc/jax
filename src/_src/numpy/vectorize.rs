//! Port of `jax/_src/numpy/vectorize.py` (signature parsing helpers).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn format_py_tuple(items: &[String]) -> String {
    match items {
        [] => "()".to_owned(),
        [one] => format!("({one},)"),
        many => format!("({})", many.join(", ")),
    }
}

fn format_shape(shape: &[usize]) -> String {
    let items: Vec<String> = shape.iter().map(usize::to_string).collect();
    format_py_tuple(&items)
}

fn format_dims(dims: &[String]) -> String {
    let items: Vec<String> = dims.iter().map(|d| format!("'{d}'")).collect();
    format_py_tuple(&items)
}

/// Exact translation of `_update_dim_sizes`.
pub fn update_dim_sizes(
    dim_sizes: &mut BTreeMap<String, usize>,
    shape: &[usize],
    core_dims: &[String],
    error_context: &str,
    is_input: bool,
) -> Result<(), CoreIrError> {
    let num_core_dims = core_dims.len();
    if is_input {
        if shape.len() < num_core_dims {
            return Err(value_error(format!(
                "input with shape {} does not have enough dimensions for all core dimensions {} {error_context}",
                format_shape(shape),
                format_dims(core_dims)
            )));
        }
    } else if shape.len() != num_core_dims {
        return Err(value_error(format!(
            "output shape {} does not match core dimensions {} {error_context}",
            format_shape(shape),
            format_dims(core_dims)
        )));
    }
    let core_shape = if num_core_dims == 0 {
        &[]
    } else {
        &shape[shape.len() - num_core_dims..]
    };
    for (dim, &size) in core_dims.iter().zip(core_shape.iter()) {
        if let Some(&existing) = dim_sizes.get(dim) {
            if size != existing {
                return Err(value_error(format!(
                    "inconsistent size for core dimension '{dim}': {size} vs {existing} {error_context}"
                )));
            }
        } else {
            dim_sizes.insert(dim.clone(), size);
        }
    }
    Ok(())
}

/// Exact translation of `_parse_input_dimensions`.
pub fn parse_input_dimensions(
    shapes: &[&[usize]],
    input_core_dims: &[Vec<String>],
    error_context: &str,
) -> Result<(Vec<usize>, BTreeMap<String, usize>), CoreIrError> {
    if shapes.len() != input_core_dims.len() {
        return Err(type_error(format!(
            "wrong number of positional arguments: expected {}, got {} {error_context}",
            input_core_dims.len(),
            shapes.len()
        )));
    }
    let mut batch_shapes: Vec<&[usize]> = Vec::with_capacity(shapes.len());
    let mut dim_sizes = BTreeMap::new();
    for (&shape, core_dims) in shapes.iter().zip(input_core_dims.iter()) {
        update_dim_sizes(&mut dim_sizes, shape, core_dims, error_context, true)?;
        let ndim = shape.len() - core_dims.len();
        batch_shapes.push(&shape[..ndim]);
    }
    let max_rank = batch_shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut broadcast_shape = vec![1usize; max_rank];
    for s in &batch_shapes {
        let offset = max_rank - s.len();
        for (i, &d) in s.iter().enumerate() {
            let cur = broadcast_shape[offset + i];
            if cur == 1 {
                broadcast_shape[offset + i] = d;
            } else if d != 1 && d != cur {
                let formatted: Vec<String> = batch_shapes.iter().map(|s| format_shape(s)).collect();
                return Err(value_error(format!(
                    "Incompatible shapes for broadcasting: shapes=[{}]",
                    formatted.join(", ")
                )));
            }
        }
    }
    Ok((broadcast_shape, dim_sizes))
}

/// Parsed NumPy generalized-ufunc signature (`(a,b),(b,c)->(a,c)`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Signature {
    pub inputs: Vec<Vec<String>>,
    pub outputs: Vec<Vec<String>>,
}

fn parse_dim_list(body: &str) -> Option<Vec<String>> {
    if body.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for dim in body.split(',') {
        if dim.is_empty() || !dim.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }
        dims.push(dim.to_owned());
    }
    Some(dims)
}

fn parse_groups(side: &str) -> Option<Vec<Vec<String>>> {
    let mut groups = Vec::new();
    let mut rest = side;
    loop {
        rest = rest.strip_prefix('(')?;
        let close = rest.find(')')?;
        let inner = &rest[..close];
        if inner.contains('(') {
            return None;
        }
        groups.push(parse_dim_list(inner)?);
        rest = &rest[close + 1..];
        if rest.is_empty() {
            return Some(groups);
        }
        rest = rest.strip_prefix(',')?;
    }
}

/// Parse a generalized ufunc signature string (source `_parse_gufunc_signature`).
pub fn parse_gufunc_signature(signature: &str) -> Result<Signature, CoreIrError> {
    let err = || value_error(format!("not a valid gufunc signature: {signature}"));
    let (lhs, rhs) = signature.split_once("->").ok_or_else(err)?;
    if rhs.contains("->") {
        return Err(err());
    }
    Ok(Signature {
        inputs: parse_groups(lhs).ok_or_else(err)?,
        outputs: parse_groups(rhs).ok_or_else(err)?,
    })
}
