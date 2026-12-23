//! Contract mapping for the `docs/ffi.ipynb` executable cells.
//!
//! FFI handlers and numerical reference kernels remain native; this file keeps the
//! notebook's static arguments, descriptors, validation, and transformation surface.

use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;
use jax::_src::ffi_examples::{
    rms_norm_bwd_call, rms_norm_call, rms_norm_fwd_call, rms_norm_fwd_outputs,
    sharded_rms_norm_call, FfiArraySpec, RmsNormTransformContract,
};
use jax::_src::ffi_examples::rms_norm_transform_contract;
use jax::_src::ffi::FfiCallDescriptor;

pub const XLA_FLAGS: &str = "--xla_force_host_platform_device_count=4";
pub const DEFAULT_EPSILON: f32 = 1e-5;
pub const INPUT_SHAPE: [usize; 2] = [8, 4];
pub const TARGET_PLATFORM: Option<&str> = Some("cpu");
pub const TARGETS: [&str; 3] = ["rms_norm", "rms_norm_fwd", "rms_norm_bwd"];
pub const HLO_FORBIDDEN_SUBSTRING: &str = "all-";

#[derive(Debug)]
pub struct NotebookCall {
    pub descriptor: FfiCallDescriptor,
    pub epsilon: f32,
}

pub fn rms_norm(input: &FfiArraySpec, epsilon: f64) -> Result<NotebookCall, CoreIrError> {
    Ok(NotebookCall { descriptor: rms_norm_call(input)?, epsilon: epsilon as f32 })
}

pub fn rms_norm_fwd(input: &FfiArraySpec, epsilon: f64) -> Result<NotebookCall, CoreIrError> {
    Ok(NotebookCall { descriptor: rms_norm_fwd_call(input)?, epsilon: epsilon as f32 })
}

pub fn rms_norm_fwd_output_specs(input: &FfiArraySpec) -> Result<Vec<FfiArraySpec>, CoreIrError> {
    rms_norm_fwd_outputs(input)
}

pub fn rms_norm_bwd(
    residual: &FfiArraySpec,
    input: &FfiArraySpec,
    cotangent: &FfiArraySpec,
) -> Result<FfiCallDescriptor, CoreIrError> {
    rms_norm_bwd_call(residual, input, cotangent)
}

pub fn sharded_rms_norm(
    input: &FfiArraySpec,
    epsilon: f64,
    platform: &str,
) -> Result<NotebookCall, CoreIrError> {
    Ok(NotebookCall {
        descriptor: sharded_rms_norm_call(input, platform)?,
        epsilon: epsilon as f32,
    })
}

pub const fn transformation_contract() -> RmsNormTransformContract {
    rms_norm_transform_contract()
}

pub fn float32_input(shape: impl Into<Vec<usize>>) -> FfiArraySpec {
    FfiArraySpec::new(shape, DType::Float32)
}
