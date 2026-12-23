//! Port of `jax/_src/cudnn/fusion.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Upstream primitive name for `cudnn_fusion_p = jax_core.Primitive("cudnn_fusion")`.
pub const CUDNN_FUSION_PRIMITIVE_NAME: &str = "cudnn_fusion";

/// Upstream custom call target name `"__cudnn$fusion"`.
pub const CUDNN_FUSION_CALL_TARGET: &str = "__cudnn$fusion";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FusionOptions {
    pub allow_reorder: bool,
}

impl FusionOptions {
    pub fn new(allow_reorder: bool) -> Self {
        Self { allow_reorder }
    }
}

/// Contract passed from the traced frontend to the native cuDNN fusion
/// lowering. The jaxpr body itself remains owned by the core IR provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionDescriptor {
    pub name: String,
    pub input_count: usize,
    pub output_count: usize,
    pub multiple_results: bool,
    pub call_target: &'static str,
}

impl FusionDescriptor {
    pub fn new(
        name: impl Into<String>,
        input_count: usize,
        output_count: usize,
    ) -> Result<Self, CoreIrError> {
        let name = name.into();
        if name.is_empty() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "cudnn_fusion name must not be empty",
            )));
        }
        Ok(Self {
            name,
            input_count,
            output_count,
            multiple_results: true,
            call_target: CUDNN_FUSION_CALL_TARGET,
        })
    }
}

pub fn custom_abstract_output_count(output_count: usize) -> Vec<usize> {
    vec![output_count; output_count]
}

/// Source lowering descriptor; native StableHLO emission is deliberately a
/// provider operation.
pub trait CudnnFusionProvider: Send + Sync {
    fn lower_fusion(&self, descriptor: &FusionDescriptor) -> Result<(), SourceError>;
}

pub fn validate_fusion_descriptor(descriptor: &FusionDescriptor) -> Result<(), CoreIrError> {
    if descriptor.output_count == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "cudnn_fusion must return at least one value",
        )));
    }
    if descriptor.call_target != CUDNN_FUSION_CALL_TARGET {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "invalid cuDNN fusion custom-call target",
        )));
    }
    Ok(())
}
