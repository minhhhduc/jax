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
