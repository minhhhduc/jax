//! Backward-compatibility test contracts for saved TensorFlow graphs.

use crate::_src::core::CoreIrError;

use super::back_compat_testdata::tf_call_tf_function::FixtureContract;
use super::flax_models::unsupported;

pub const MODULE_NAME: &str = "back_compat_tf_test";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackCompatContract {
    pub single_input_only: bool,
    pub requires_tensorflow_graph: bool,
    pub fixture: FixtureContract,
}

pub const fn contract() -> BackCompatContract {
    BackCompatContract {
        single_input_only: true,
        requires_tensorflow_graph: true,
        fixture: super::back_compat_testdata::tf_call_tf_function::fixture(),
    }
}

pub fn serialize_directory_contract() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.back_compat_tf_test TensorFlow SavedModel serialization"))
}

pub fn deserialize_directory_contract() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.back_compat_tf_test TensorFlow SavedModel loading"))
}
