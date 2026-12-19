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
