//! Source translation of `jax/_src/pallas/fuser/custom_fusion_lib.py`
//! (`CustomEvalContext` and rule validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const PRIMITIVE_NAME: &str = "custom_fusion";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomEvalContext {
    pub out_block_specs: Vec<String>,
    pub out_block_indices: Vec<usize>,
    pub scalar_prefetch: Option<String>,
}

/// Frontend state carried by one `custom_fusion` registration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomFusionContract {
    pub func_name: String,
    pub has_eval_rule: bool,
    pub has_pull_block_spec_rule: bool,
    pub has_push_block_spec_rule: bool,
}

#[allow(non_camel_case_types)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct custom_fusion {
    pub contract: CustomFusionContract,
}

impl custom_fusion {
    pub fn new(func_name: impl Into<String>) -> Self {
        Self {
            contract: CustomFusionContract {
                func_name: func_name.into(),
                has_eval_rule: false,
                has_pull_block_spec_rule: false,
                has_push_block_spec_rule: false,
            },
        }
    }

    pub fn def_eval_rule(&mut self) {
        self.contract.has_eval_rule = true;
    }

    pub fn def_pull_block_spec(&mut self) {
        self.contract.has_pull_block_spec_rule = true;
    }

    pub fn def_push_block_spec(&mut self) {
        self.contract.has_push_block_spec_rule = true;
    }

    pub fn def_pallas_impl(&mut self) {}

    pub fn validate(&self) -> Result<(), CoreIrError> {
        self.contract.validate()
    }
}

impl CustomFusionContract {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        validate_custom_fusion_rules(
            &self.func_name,
            self.has_eval_rule,
            self.has_pull_block_spec_rule,
        )?;
        if !self.has_push_block_spec_rule {
            return Err(value_error(
                "custom_fusion is missing a push_block_spec rule (use def_push_block_spec to define one).",
            ));
        }
        Ok(())
    }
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

/// Match `_custom_fusion_effectful_abstract_eval` for the effect metadata that
/// reaches the native lowering boundary.
pub fn validate_custom_fusion_effects(
    func_src_info: &str,
    effects: &[String],
    pallas_effects: Option<&[String]>,
) -> Result<(), CoreIrError> {
    if !effects.is_empty() {
        return Err(not_implemented(format!(
            "custom_fusion-decorated function {func_src_info} has effects, which is not yet supported: {effects:?}"
        )));
    }
    if let Some(pallas_effects) = pallas_effects {
        if !pallas_effects.is_empty() {
            return Err(not_implemented(format!(
                "custom_fusion-decorated function {func_src_info} has a pallas_impl with effects, which is not yet supported: {pallas_effects:?}"
            )));
        }
    }
    Ok(())
}

/// Match the source pallas-implementation output abstract-value check.
pub fn validate_custom_fusion_outputs(
    func_src_info: &str,
    outputs: &[(&[usize], &str)],
    pallas_outputs: Option<&[(&[usize], &str)]>,
) -> Result<(), CoreIrError> {
    let Some(pallas_outputs) = pallas_outputs else {
        return Ok(());
    };
    if outputs.len() != pallas_outputs.len()
        || outputs
            .iter()
            .zip(pallas_outputs.iter())
            .any(|(left, right)| left != right)
    {
        return Err(value_error(format!(
            "custom_fusion-decorated function {func_src_info} and its pallas_impl have mismatched output abstract values: {outputs:?} vs {pallas_outputs:?}"
        )));
    }
    Ok(())
}

/// The custom-fusion decorator itself needs the tracing/primitive registry
/// boundary; rule and abstract-value validation remain available above.
pub fn custom_fusion_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.custom_fusion (primitive tracing)",
    }
}
