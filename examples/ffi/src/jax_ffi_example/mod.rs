//! Python-free frontend contracts for `jax/examples/ffi/src/jax_ffi_example`.

use std::collections::BTreeMap;

use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::ffi::{
    register_ffi_target, register_ffi_target_default, FfiCallDescriptor, FfiCallOptions,
};

pub mod cpu_examples;
pub mod cuda_examples;
pub mod gpu_examples;
pub mod rms_norm;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArraySpec {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl ArraySpec {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self { shape: shape.into(), dtype }
    }

    pub fn without_last_dim(&self) -> Self {
        Self::new(self.shape[..self.shape.len().saturating_sub(1)].to_vec(), self.dtype)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Attribute {
    I32(i32),
    I64(i64),
    U64(u64),
    F32(f32),
    I32Array(Vec<i32>),
    String(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct FfiExampleCall {
    pub descriptor: FfiCallDescriptor,
    pub platform: Option<&'static str>,
    pub attributes: BTreeMap<String, Attribute>,
    pub outputs: Vec<ArraySpec>,
}

pub(crate) fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub(crate) fn make_call(
    target: &str,
    platform: &'static str,
    input_count: usize,
    output_count: usize,
    vmap_method: Option<&str>,
    aliases: Vec<(usize, usize)>,
    attributes: BTreeMap<String, Attribute>,
    outputs: Vec<ArraySpec>,
) -> Result<FfiExampleCall, CoreIrError> {
    let mut options = FfiCallOptions::new(target);
    options.set_vmap_method(vmap_method)?;
    let descriptor = options.descriptor(input_count, output_count, None, None, aliases)?;
    Ok(FfiExampleCall { descriptor, platform: Some(platform), attributes, outputs })
}

pub(crate) fn make_call_default(
    target: &str,
    input_count: usize,
    output_count: usize,
    vmap_method: Option<&str>,
    aliases: Vec<(usize, usize)>,
    attributes: BTreeMap<String, Attribute>,
    outputs: Vec<ArraySpec>,
) -> Result<FfiExampleCall, CoreIrError> {
    let mut options = FfiCallOptions::new(target);
    options.set_vmap_method(vmap_method)?;
    let descriptor = options.descriptor(input_count, output_count, None, None, aliases)?;
    Ok(FfiExampleCall { descriptor, platform: None, attributes, outputs })
}

pub(crate) fn register_targets(targets: &[&str], platform: &'static str) {
    for target in targets {
        register_ffi_target(*target, platform);
    }
}

pub(crate) fn register_targets_default(targets: &[&str]) {
    for target in targets {
        register_ffi_target_default(*target);
    }
}
