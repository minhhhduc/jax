//! Port of `jax/_src/export/shape_poly.py` (symbolic shape dimension parsing).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Supported non-polynomial operations in upstream `_DimFactor`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DimFactorOp {
    FloorDiv,
    Mod,
    Max,
    Min,
}

impl DimFactorOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FloorDiv => "floordiv",
            Self::Mod => "mod",
            Self::Max => "max",
            Self::Min => "min",
        }
    }
}

/// Subset port of upstream `_DimFactor` supporting variables and `floordiv`/`mod`/`max`/`min`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DimFactor {
    Var(String),
    Op {
        op: DimFactorOp,
        operands: Vec<DimExpr>,
    },
}

impl DimFactor {
    pub fn from_var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    pub fn from_operation(op: DimFactorOp, operands: Vec<DimExpr>) -> Self {
        Self::Op { op, operands }
    }

    pub fn get_vars(&self) -> BTreeSet<String> {
        match self {
            Self::Var(v) => BTreeSet::from([v.clone()]),
            Self::Op { operands, .. } => operands.iter().flat_map(DimExpr::get_vars).collect(),
        }
    }

    pub fn evaluate(&self, env: &BTreeMap<String, usize>) -> Result<usize, CoreIrError> {
        match self {
            Self::Var(name) => env.get(name).copied().ok_or_else(|| {
                value_error(format!(
                    "Encountered dimension variable '{name}' that is not appearing in the shapes of the function arguments."
                ))
            }),
            Self::Op { op, operands } => {
                if operands.len() != 2 {
                    return Err(value_error(format!(
                        "{} expects 2 operands, got {}",
                        op.as_str(),
                        operands.len()
                    )));
                }
                let lhs = operands[0].evaluate(env)?;
                let rhs = operands[1].evaluate(env)?;
                match op {
                    DimFactorOp::FloorDiv => {
                        if rhs == 0 {
                            return Err(value_error("division by zero in floordiv"));
                        }
                        Ok(lhs / rhs)
                    }
                    DimFactorOp::Mod => {
                        if rhs == 0 {
                            return Err(value_error("modulo by zero in mod"));
                        }
                        Ok(lhs % rhs)
                    }
                    DimFactorOp::Max => Ok(lhs.max(rhs)),
                    DimFactorOp::Min => Ok(lhs.min(rhs)),
                }
            }
        }
    }
}

impl fmt::Display for DimFactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(v) => f.write_str(v),
            Self::Op { op, operands } => {
                let args = operands
                    .iter()
                    .map(|o| match o {
                        DimExpr::Const(c) => c.to_string(),
                        DimExpr::Var(v) => v.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(f, "{}({args})", op.as_str())
            }
        }
    }
}

/// One dimension in a polymorphic shape specification.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DimExpr {
    Const(usize),
    Var(String),
}

impl DimExpr {
    /// Collect all dimension variables referenced by this expression.
    pub fn get_vars(&self) -> BTreeSet<String> {
        match self {
            Self::Const(_) => BTreeSet::new(),
            Self::Var(name) => BTreeSet::from([name.clone()]),
        }
    }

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
