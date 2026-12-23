//! Keras reuse example contract; Keras execution remains provider-owned.

use crate::_src::core::CoreIrError;

use super::mnist_lib::{ModelKind, INPUT_SHAPE, TRAIN_BATCH_SIZE};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KerasReuseContract {
    pub model: ModelKind,
    pub feature_only: bool,
    pub input_shape: [usize; 3],
    pub batch_size: usize,
    pub classifier_units: usize,
}

pub fn contract(model: ModelKind) -> KerasReuseContract {
    KerasReuseContract {
        model,
        feature_only: true,
        input_shape: INPUT_SHAPE,
        batch_size: TRAIN_BATCH_SIZE,
        classifier_units: 10,
    }
}

pub fn run(_contract: KerasReuseContract) -> Result<(), CoreIrError> {
    Err(CoreIrError::UnsupportedProvider { operation: "jax2tf.examples Keras runtime" })
}
