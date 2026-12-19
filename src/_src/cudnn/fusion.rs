//! Port of `jax/_src/cudnn/fusion.py`.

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
