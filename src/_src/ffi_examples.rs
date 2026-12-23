//! Frontend contracts from `jax/docs/ffi.py`.
//!
//! The foreign handlers remain native. This module only builds the descriptors
//! and validates the metadata that crosses the FFI boundary.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::ffi::{register_ffi_target_default, FfiCallDescriptor, FfiCallOptions};

fn error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FfiArraySpec {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl FfiArraySpec {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self { shape: shape.into(), dtype }
    }

    pub fn without_last_dim(&self) -> Self {
        Self::new(self.shape[..self.shape.len().saturating_sub(1)].to_vec(), self.dtype)
    }
}

fn validate_float32(input: &FfiArraySpec) -> Result<(), CoreIrError> {
    if input.dtype != DType::Float32 {
        return Err(error(
            SourceErrorClass::ValueError,
            "Only the float32 dtype is implemented by rms_norm",
        ));
    }
    Ok(())
}

fn descriptor(
    target: &str,
    input_count: usize,
    output_count: usize,
    vmap_method: Option<&str>,
) -> Result<FfiCallDescriptor, CoreIrError> {
    let mut options = FfiCallOptions::new(target);
    options.set_vmap_method(vmap_method)?;
    options.descriptor(input_count, output_count, None, None, Vec::new())
}

/// Register the three CPU targets used by the tutorial's typed FFI calls.
pub fn register_rms_norm_targets() {
    for name in ["rms_norm", "rms_norm_fwd", "rms_norm_bwd"] {
        register_ffi_target_default(name);
    }
}

pub fn rms_norm_call(input: &FfiArraySpec) -> Result<FfiCallDescriptor, CoreIrError> {
    validate_float32(input)?;
    descriptor("rms_norm", 1, 1, None)
}

pub fn rms_norm_fwd_call(input: &FfiArraySpec) -> Result<FfiCallDescriptor, CoreIrError> {
    validate_float32(input)?;
    descriptor("rms_norm_fwd", 1, 2, None)
}

pub fn rms_norm_fwd_outputs(input: &FfiArraySpec) -> Result<Vec<FfiArraySpec>, CoreIrError> {
    validate_float32(input)?;
    Ok(vec![input.clone(), input.without_last_dim()])
}

pub fn rms_norm_bwd_call(
    residual: &FfiArraySpec,
    input: &FfiArraySpec,
    cotangent: &FfiArraySpec,
) -> Result<FfiCallDescriptor, CoreIrError> {
    validate_float32(input)?;
    if residual != &input.without_last_dim() || cotangent != input {
        return Err(error(
            SourceErrorClass::ValueError,
            "RmsNorm backward residual and cotangent shapes do not match",
        ));
    }
    descriptor("rms_norm_bwd", 3, 1, None)
}

/// Select the registered FFI target from the lowercase abstract platform name.
pub fn target_for_platform(platform: &str) -> Result<&'static str, CoreIrError> {
    match platform {
        "cpu" => Ok("rms_norm"),
        "cuda" => Ok("rms_norm_cuda"),
        _ => Err(error(
            SourceErrorClass::KeyError,
            format!("Unsupported FFI platform: {platform}"),
        )),
    }
}

pub fn sharded_rms_norm_call(
    input: &FfiArraySpec,
    platform: &str,
) -> Result<FfiCallDescriptor, CoreIrError> {
    validate_float32(input)?;
    descriptor(target_for_platform(platform)?, 1, 1, None)
}

/// The transformation surface implemented by the tutorial's HiJAX primitive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RmsNormTransformContract {
    pub vjp: bool,
    pub jvp: bool,
    pub batch: bool,
    pub first_order_only: bool,
}

pub const fn rms_norm_transform_contract() -> RmsNormTransformContract {
    RmsNormTransformContract { vjp: true, jvp: true, batch: true, first_order_only: true }
}

/// Build the deprecated direct-FFI batching descriptor.
pub fn legacy_vmap_call(
    input: &FfiArraySpec,
    method: &str,
) -> Result<FfiCallDescriptor, CoreIrError> {
    validate_float32(input)?;
    descriptor("rms_norm", 1, 1, Some(method))
}
