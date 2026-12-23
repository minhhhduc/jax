//! Contract metadata for the two JAX-to-TensorFlow MNIST examples.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const TRAIN_BATCH_SIZE: usize = 128;
pub const TEST_BATCH_SIZE: usize = 16;
pub const INPUT_SHAPE: [usize; 3] = [28, 28, 1];
pub const LAYER_SIZES: [usize; 4] = [784, 512, 512, 10];
pub const PARAM_SCALE: f32 = 0.1;
pub const STEP_SIZE: f32 = 0.001;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DatasetSplit {
    Train,
    Test,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DatasetContract {
    pub split: DatasetSplit,
    pub batch_size: usize,
    pub drop_remainder: bool,
    pub shuffle_buffer: usize,
}

pub fn load_mnist(split: DatasetSplit, batch_size: usize) -> Result<DatasetContract, CoreIrError> {
    if batch_size == 0 {
        return Err(value_error("batch_size must be positive"));
    }
    Ok(DatasetContract { split, batch_size, drop_remainder: true, shuffle_buffer: 1000 })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelKind {
    PureJax,
    Flax,
}

impl ModelKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::PureJax => "mnist_pure_jax",
            Self::Flax => "mnist_flax",
        }
    }

    pub fn parse(name: &str) -> Result<Self, CoreIrError> {
        match name {
            "mnist_pure_jax" => Ok(Self::PureJax),
            "mnist_flax" => Ok(Self::Flax),
            _ => Err(value_error(format!("Unrecognized model: {name}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelContract {
    pub kind: ModelKind,
    pub with_classifier: bool,
    pub output_width: usize,
}

pub fn model_contract(kind: ModelKind, with_classifier: bool) -> ModelContract {
    let output_width = if with_classifier {
        10
    } else {
        match kind {
            ModelKind::PureJax => 512,
            ModelKind::Flax => 256,
        }
    };
    ModelContract { kind, with_classifier, output_width }
}

pub fn train_contract(
    kind: ModelKind,
    num_epochs: usize,
    with_classifier: bool,
) -> Result<ModelContract, CoreIrError> {
    if num_epochs == 0 {
        return Err(value_error("num_epochs must be at least 1"));
    }
    Ok(model_contract(kind, with_classifier))
}

pub fn run_training(_contract: ModelContract) -> Result<(), CoreIrError> {
    Err(CoreIrError::UnsupportedProvider { operation: "jax2tf.examples MNIST training runtime" })
}

pub fn plot_images() -> Result<(), CoreIrError> {
    Err(CoreIrError::UnsupportedProvider { operation: "jax2tf.examples MNIST plotting runtime" })
}
