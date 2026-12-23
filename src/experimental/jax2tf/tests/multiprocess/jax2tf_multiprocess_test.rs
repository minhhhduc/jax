//! Contract for the multiprocess pjit export fixture.

use crate::_src::core::CoreIrError;
use crate::experimental::jax2tf::ConvertOptions;

use super::super::flax_models::unsupported;

pub const MODULE_NAME: &str = "jax2tf_multiprocess_test";
pub const MESH_SHAPE: [usize; 2] = [4, 2];
pub const MESH_AXES: [&str; 2] = ["x", "y"];
pub const CPU_ENVIRONMENT: &str = "JAX2TF_MULTIPROCESS_TF_ON_CPU";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MultiProcessContract {
    pub requires_tensorflow: bool,
    pub skipped_without_tensorflow: bool,
    pub mesh_shape: [usize; 2],
}

pub const fn contract() -> MultiProcessContract {
    MultiProcessContract { requires_tensorflow: true, skipped_without_tensorflow: true, mesh_shape: MESH_SHAPE }
}

pub fn convert_options(use_cpu_tf: bool) -> ConvertOptions {
    if use_cpu_tf { ConvertOptions::default().with_platforms(["cpu"]) } else { ConvertOptions::default() }
}

pub fn run() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.multiprocess pjit/TF multiprocess runtime"))
}
