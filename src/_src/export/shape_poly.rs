//! Port of `jax/_src/export/shape_poly.py` (symbolic shape dimension parsing).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// One dimension in a polymorphic shape specification.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DimExpr {
    Const(usize),
    Var(String),
}

impl DimExpr {
    /// Evaluate this dimension given concrete bindings for symbolic variables.
    pub fn evaluate(&self, env: &BTreeMap<String, usize>) -> Result<usize, CoreIrError> {
        match self {
            Self::Const(v) => Ok(*v),
            Self::Var(name) => env.get(name).copied().ok_or_else(|| {
                value_error(format!("unbound symbolic dimension variable '{name}'"))
            }),
        }
    }
}

/// Parse a comma-separated symbolic shape specification such as `"b, _, 4"`.
///
/// `_` marks an anonymous dimension and is replaced with `_dim{i}` matching
/// upstream convention.
pub fn symbolic_shape(shape_spec: &str) -> Result<Vec<DimExpr>, CoreIrError> {
    let trimmed = shape_spec.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (idx, raw) in trimmed.split(',').enumerate() {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if let Ok(val) = tok.parse::<usize>() {
            out.push(DimExpr::Const(val));
        } else if tok == "_" {
            out.push(DimExpr::Var(format!("_dim{idx}")));
        } else if tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            out.push(DimExpr::Var(tok.to_owned()));
        } else {
            return Err(value_error(format!("invalid symbolic dimension token {tok:?}")));
        }
    }
    Ok(out)
}
