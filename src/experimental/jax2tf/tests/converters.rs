//! Converter registry contracts for the jax2tf model harness.

use crate::_src::core::CoreIrError;
use crate::experimental::jax2tf::ConvertOptions;

use super::flax_models::unsupported;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Converter {
    pub name: &'static str,
    pub compare_numerics: bool,
}

pub const ALL_CONVERTERS: &[Converter] = &[
    Converter { name: "jax2tf_xla", compare_numerics: true },
    Converter { name: "jax2tf_noxla", compare_numerics: true },
    Converter { name: "jax2tfjs", compare_numerics: false },
];

pub fn jax2tf_convert(enable_xla: bool) -> ConvertOptions {
    ConvertOptions::default().with_enable_xla(enable_xla)
}

pub fn jax2tfjs() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.converters TensorFlow.js runtime"))
}
