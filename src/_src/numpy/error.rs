//! Port of `jax/_src/numpy/error.py` (error checking category validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Supported runtime error-checking categories (`"nan"`, `"divide"`, `"oob"`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Category {
    Nan,
    Divide,
    Oob,
}

/// Runtime error-checking behavior matching `Literal["ignore", "raise"]`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Behavior {
    Ignore,
    Raise,
}

/// Resolved error-checking settings matching upstream `error_checking_behavior.__init__`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ErrorCheckingSettings {
    pub nan: Option<Behavior>,
    pub divide: Option<Behavior>,
    pub oob: Option<Behavior>,
}

impl ErrorCheckingSettings {
    pub fn resolve(
        all: Option<Behavior>,
        nan: Option<Behavior>,
        divide: Option<Behavior>,
        oob: Option<Behavior>,
    ) -> Self {
        Self {
            nan: nan.or(all),
            divide: divide.or(all),
            oob: oob.or(all),
        }
    }
}

/// Exact upstream check for NaN values (`"NaN encountered"`).
pub fn check_nan_slice(values: &[f64], behavior: Behavior) -> Result<(), CoreIrError> {
    if behavior == Behavior::Ignore {
        return Ok(());
    }
    if values.iter().any(|v| v.is_nan()) {
        return Err(value_error("NaN encountered"));
    }
    Ok(())
}

/// Exact upstream check for division by zero (`"Division by zero encountered"`).
pub fn check_divide_by_zero_slice(values: &[f64], behavior: Behavior) -> Result<(), CoreIrError> {
    if behavior == Behavior::Ignore {
        return Ok(());
    }
    if values.iter().any(|&v| v == 0.0) {
        return Err(value_error("Division by zero encountered"));
    }
    Ok(())
}

/// Exact upstream check for OOB gather indices.
pub fn check_precondition_oob_gather(
    shape: &[i64],
    gather_indices: &[i64],
    behavior: Behavior,
) -> Result<(), CoreIrError> {
    if behavior == Behavior::Ignore || gather_indices.is_empty() {
        return Ok(());
    }
    let min_idx = *gather_indices.iter().min().unwrap();
    let max_idx = *gather_indices.iter().max().unwrap();
    for &dim in shape {
        if min_idx < -dim || max_idx >= dim {
            return Err(value_error(
                "Out of bounds encountered before calling `lax.gather`",
            ));
        }
    }
    Ok(())
}

/// Validate error-checking category string matching `_is_category_disabled`.
pub fn parse_category(category: &str) -> Result<Category, CoreIrError> {
    match category {
        "nan" => Err(value_error(
            "nan is deprecated. Use `_set_error_if_nan` instead.",
        )),
        "divide" => Err(value_error(
            "divide is deprecated. Use `_set_error_if_divide_by_zero` instead.",
        )),
        "oob" => Ok(Category::Oob),
        other => Err(value_error(format!("Invalid category: {other}"))),
    }
}
