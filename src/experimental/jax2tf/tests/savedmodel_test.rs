//! SavedModel conversion contracts; serialization is delegated to TensorFlow.

use crate::_src::core::CoreIrError;

use super::flax_models::{unsupported, value_error};

pub const TEST_CLASS: &str = "SavedModelTest";
pub const TEST_CASES: &[&str] = &[
    "test_eval", "test_gradient", "test_gradient_nested", "test_gradient_disabled",
    "test_save_without_gradients", "test_save_without_embedding_params", "test_save_grad_integers",
    "test_pytree", "test_xla_context_preserved_slice", "test_xla_context_preserved_gather",
    "test_tf_mix_jax_with_uncompilableble",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SavedModelOptions {
    pub with_gradient: bool,
    pub save_gradients: bool,
    pub embed_params: bool,
}

impl Default for SavedModelOptions {
    fn default() -> Self { Self { with_gradient: true, save_gradients: true, embed_params: true } }
}

impl SavedModelOptions {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if !self.save_gradients && self.with_gradient {
            return Ok(());
        }
        Ok(())
    }
}

pub fn has_test_case(name: &str) -> bool { TEST_CASES.contains(&name) }

pub fn warning_message() -> &'static str {
    "jax2tf.convert with native_serialization=False is deprecated"
}

pub fn save_and_load_model(_options: SavedModelOptions) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.savedmodel_test TensorFlow SavedModel runtime"))
}

pub fn validate_input_signature(has_signature: bool, has_args: bool) -> Result<(), CoreIrError> {
    if has_signature == has_args {
        return Err(value_error("exactly one of input_signature or input_args must be provided"));
    }
    Ok(())
}
