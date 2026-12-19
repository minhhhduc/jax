//! Source translation of `jax/_src/pallas/fuser/custom_fusion_lib.py`
//! (`CustomEvalContext` and rule validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const PRIMITIVE_NAME: &str = "custom_fusion";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomEvalContext {
    pub out_block_specs: Vec<String>,
    pub out_block_indices: Vec<usize>,
    pub scalar_prefetch: Option<String>,
}

/// Validates that required `custom_fusion` rules are registered.
pub fn validate_custom_fusion_rules(
    func_name: &str,
    has_eval_rule: bool,
    has_pull_block_spec_rule: bool,
) -> Result<(), CoreIrError> {
    if !has_eval_rule {
        return Err(value_error(format!(
            "custom_fusion-decorated function {func_name} is missing an evaluation rule (use def_eval_rule to define one)."
        )));
    }
    if !has_pull_block_spec_rule {
        return Err(value_error(format!(
            "custom_fusion-decorated function {func_name} is missing a pull_block_spec rule (use def_pull_block_spec to define one)."
        )));
    }
    Ok(())
}
