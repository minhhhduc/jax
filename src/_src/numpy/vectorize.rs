//! Port of `jax/_src/numpy/vectorize.py` (signature parsing helpers).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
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
                "input with shape {shape:?} does not have enough dimensions for all core dimensions {core_dims:?} {error_context}"
            )));
        }
    } else if shape.len() != num_core_dims {
        return Err(value_error(format!(
            "output shape {shape:?} does not match core dimensions {core_dims:?} {error_context}"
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
                    "inconsistent size for core dimension {dim:?}: {size} vs {existing} {error_context}"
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
    for s in batch_shapes {
        let offset = max_rank - s.len();
        for (i, &d) in s.iter().enumerate() {
            let cur = broadcast_shape[offset + i];
            if cur == 1 {
                broadcast_shape[offset + i] = d;
            } else if d != 1 && d != cur {
                return Err(value_error(format!(
                    "Incompatible shapes for broadcasting: {cur} vs {d}"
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

fn parse_dim_list(group: &str) -> Result<Vec<String>, CoreIrError> {
    let inner = group.trim();
    if !inner.starts_with('(') || !inner.ends_with(')') {
        return Err(value_error(format!(
            "invalid generalized ufunc signature group {group:?}"
        )));
    }
    let body = inner[1..inner.len() - 1].trim();
    if body.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for raw in body.split(',') {
        let dim = raw.trim();
        if dim.is_empty() || !dim.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(value_error(format!(
                "invalid dimension name {dim:?} in signature group {group:?}"
            )));
        }
        dims.push(dim.to_owned());
    }
    Ok(dims)
}

fn parse_groups(side: &str) -> Result<Vec<Vec<String>>, CoreIrError> {
    let mut groups = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in side.char_indices() {
        match ch {
            '(' => {
                if start.is_some() {
                    return Err(value_error("nested parentheses in gufunc signature"));
                }
                start = Some(idx);
            }
            ')' => {
                let s = start
                    .take()
                    .ok_or_else(|| value_error("unmatched ')' in gufunc signature"))?;
                groups.push(parse_dim_list(&side[s..=idx])?);
            }
            ',' | ' ' | '\t' => {}
            _ if start.is_some() => {}
            other => {
                return Err(value_error(format!(
                    "unexpected character {other:?} in gufunc signature"
                )));
            }
        }
    }
    if start.is_some() {
        return Err(value_error("unclosed '(' in gufunc signature"));
    }
    Ok(groups)
}

/// Parse a generalized ufunc signature string (source `_parse_gufunc_signature`).
pub fn parse_gufunc_signature(signature: &str) -> Result<Signature, CoreIrError> {
    let (lhs, rhs) = signature
        .split_once("->")
        .ok_or_else(|| value_error(format!("signature missing '->': {signature:?}")))?;
    if rhs.contains("->") {
        return Err(value_error(format!(
            "signature contains multiple '->': {signature:?}"
        )));
    }
    Ok(Signature {
        inputs: parse_groups(lhs)?,
        outputs: parse_groups(rhs)?,
    })
}
