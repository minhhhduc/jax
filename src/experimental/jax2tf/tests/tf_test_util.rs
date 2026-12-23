//! Shared jax2tf test-harness contracts without a TensorFlow runtime dependency.

use crate::_src::core::CoreIrError;

use super::{flax_models::{unsupported, value_error}, model_harness::TensorSpec};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TfExecutionMode { Eager, Graph, Compiled }

impl TfExecutionMode {
    pub fn parse(mode: &str) -> Result<Self, CoreIrError> {
        match mode {
            "eager" => Ok(Self::Eager), "graph" => Ok(Self::Graph), "compiled" => Ok(Self::Compiled),
            value => Err(value_error(format!("Expected 'eager', 'graph', or 'compiled' for mode: got '{value}'"))),
        }
    }

    pub fn jit_compile(self) -> bool { matches!(self, Self::Compiled) }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunContract {
    pub mode: TfExecutionMode,
    pub input_signature: Vec<TensorSpec>,
}

pub fn run_contract(mode: &str, input_signature: Vec<TensorSpec>) -> Result<RunContract, CoreIrError> {
    Ok(RunContract { mode: TfExecutionMode::parse(mode)?, input_signature })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnconnectedGradients { Zero, None }

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SaveLoadContract {
    pub save_gradients: bool,
    pub input_signature: Option<Vec<TensorSpec>>,
    pub input_args_present: bool,
}

impl SaveLoadContract {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.input_signature.is_some() == self.input_args_present {
            return Err(value_error("exactly one of input_signature or input_args must be provided"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JaxToTfTestCaseConfig {
    pub use_max_serialization_version: bool,
    pub numpy_rank_promotion: &'static str,
    pub numpy_dtype_promotion: &'static str,
    pub legacy_prng_key: &'static str,
    pub debug_key_reuse: bool,
}

impl Default for JaxToTfTestCaseConfig {
    fn default() -> Self {
        Self { use_max_serialization_version: true, numpy_rank_promotion: "allow", numpy_dtype_promotion: "standard", legacy_prng_key: "allow", debug_key_reuse: false }
    }
}

pub fn max_serialization_version(
    current: u32,
    export_max: u32,
    tf_call_module_max: u32,
    minimum: u32,
    use_max: bool,
) -> Result<u32, CoreIrError> {
    let version = if use_max { export_max.min(tf_call_module_max) } else { current };
    if version < minimum { return Err(value_error("serialization version is below the supported minimum")); }
    Ok(version)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transform { Jit, Jvp, Grad, Vmap, JvpVmap, GradVmap }

pub fn parse_transform(value: Option<&str>) -> Result<Option<Transform>, CoreIrError> {
    match value {
        None => Ok(None),
        Some("jit") => Ok(Some(Transform::Jit)), Some("jvp") => Ok(Some(Transform::Jvp)),
        Some("grad") => Ok(Some(Transform::Grad)), Some("vmap") => Ok(Some(Transform::Vmap)),
        Some("jvp_vmap") => Ok(Some(Transform::JvpVmap)), Some("grad_vmap") => Ok(Some(Transform::GradVmap)),
        Some(value) => Err(value_error(format!("unknown transform: {value}"))),
    }
}

pub fn transform_runtime() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.tf_test_util TensorFlow runtime"))
}
