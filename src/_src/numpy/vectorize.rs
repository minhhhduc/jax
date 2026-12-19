//! Port of `jax/_src/numpy/vectorize.py` (signature parsing helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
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
