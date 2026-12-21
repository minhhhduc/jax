//! Source translation of `jax/experimental/mosaic/gpu/layout_inference.py`
//! (`DEFAULT_LAYOUT_INFERENCE_FUEL`, `VariableType`, and `ValueSite`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "layout_inference";
pub const DEFAULT_LAYOUT_INFERENCE_FUEL: usize = 100_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum VariableType {
    Operand = 0,
    Result = 1,
    Argument = 2,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValueSite {
    pub operation: String,
    pub var_type: VariableType,
    pub index: usize,
    pub region_index: Option<usize>,
}

impl ValueSite {
    pub fn new(
        operation: impl Into<String>,
        var_type: VariableType,
        index: usize,
        region_index: Option<usize>,
    ) -> Result<Self, CoreIrError> {
        let is_arg = var_type == VariableType::Argument;
        if is_arg != region_index.is_some() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "region_index must be Some iff var_type is Argument",
            )));
        }
        Ok(Self {
            operation: operation.into(),
            var_type,
            index,
            region_index,
        })
    }
}

impl std::fmt::Display for ValueSite {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let suffix = match self.var_type {
            VariableType::Operand => 'o',
            VariableType::Result => 'r',
            VariableType::Argument => 'a',
        };
        write!(formatter, "{}:{}-{}", self.operation, suffix, self.index)
    }
}

/// Whether an SM architecture is Hopper, matching the layout-inference policy.
pub fn is_hopper(arch: (usize, usize)) -> bool {
    arch == (9, 0)
}

/// Return the prime factors of a positive integer in ascending order.
pub fn prime_decomposition(mut value: usize) -> Result<Vec<usize>, CoreIrError> {
    if value == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "prime decomposition requires a positive integer",
        )));
    }
    let mut factors = Vec::new();
    let mut divisor = 2usize;
    while divisor <= value / divisor {
        while value.is_multiple_of(divisor) {
            value /= divisor;
            factors.push(divisor);
        }
        divisor += 1;
    }
    if value > 1 {
        factors.push(value);
    }
    Ok(factors)
}
