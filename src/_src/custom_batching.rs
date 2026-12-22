//! Port of `jax/_src/custom_batching.py` (custom vmap descriptor metadata).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomVmapOptions {
    pub name: String,
    pub nondiff_argnums: Vec<usize>,
}

impl CustomVmapOptions {
    pub fn new(name: impl Into<String>, nondiff_argnums: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            nondiff_argnums,
        }
    }
}

pub type CustomVmapFunction =
    Arc<dyn Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> + Send + Sync>;
pub type CustomVmapRule = Arc<
    dyn Fn(usize, &[bool], &[CoreIrValue])
            -> Result<(Vec<CoreIrValue>, Vec<bool>), CoreIrError>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct CustomVmapDescriptor {
    pub options: CustomVmapOptions,
    function: CustomVmapFunction,
    rule: Option<CustomVmapRule>,
}

impl CustomVmapDescriptor {
    pub fn new(function: CustomVmapFunction, options: CustomVmapOptions) -> Self {
        Self {
            options,
            function,
            rule: None,
        }
    }

    pub fn def_vmap(&mut self, rule: CustomVmapRule) {
        self.rule = Some(rule);
    }

    pub fn invoke(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        (self.function)(args)
    }

    pub fn invoke_vmap(
        &self,
        axis_size: usize,
        in_batched: &[bool],
        args: &[CoreIrValue],
    ) -> Result<(Vec<CoreIrValue>, Vec<bool>), CoreIrError> {
        validate_vmap_inputs(axis_size, args.len(), in_batched.len())?;
        let rule = self.rule.as_ref().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::AttributeError,
                format!(
                    "No batching rule defined for custom_vmap function {} using def_vmap.",
                    self.options.name
                ),
            ))
        })?;
        let (outputs, out_batched) = rule(axis_size, in_batched, args)?;
        validate_vmap_rule_contract(outputs.len(), out_batched.len())?;
        Ok((outputs, out_batched))
    }
}

pub fn validate_vmap_rule_contract(
    output_count: usize,
    out_batched_count: usize,
) -> Result<(), CoreIrError> {
    if output_count != out_batched_count {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "custom vmap rule output and batching specification have different structures",
        )));
    }
    Ok(())
}

fn validate_vmap_inputs(
    axis_size: usize,
    input_count: usize,
    in_batched_count: usize,
) -> Result<(), CoreIrError> {
    if axis_size == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "custom vmap rule requires a positive axis size",
        )));
    }
    if input_count != in_batched_count {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "structure of input value and input batching specification do not match",
        )));
    }
    Ok(())
}
