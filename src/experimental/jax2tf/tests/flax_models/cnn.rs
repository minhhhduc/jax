//! Contract for the Flax MNIST CNN fixture.

use crate::_src::core::CoreIrError;

use super::unsupported;

pub const MODULE_NAME: &str = "cnn";
pub const SYMBOLS: &[&str] = &["CNN"];
pub const HIDDEN_WIDTH: usize = 256;
pub const OUTPUT_CLASSES: usize = 10;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CnnContract {
    pub hidden_width: usize,
    pub output_classes: usize,
}

pub const fn contract() -> CnnContract {
    CnnContract { hidden_width: HIDDEN_WIDTH, output_classes: OUTPUT_CLASSES }
}

pub fn run(_model: CnnContract) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.cnn Flax runtime"))
}
