//! SavedModel conversion contracts; TensorFlow saving remains provider-owned.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

use super::mnist_lib::INPUT_SHAPE;

pub const DEFAULT_SERVING_SIGNATURE_NAME: &str = "serving_default";

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSignature {
    pub shape: Vec<Option<usize>>,
    pub dtype: &'static str,
}

impl TensorSignature {
    pub fn new(shape: impl IntoIterator<Item = Option<usize>>) -> Self {
        Self { shape: shape.into_iter().collect(), dtype: "float32" }
    }

    pub fn mnist(batch: Option<usize>) -> Self {
        let mut shape = vec![batch];
        shape.extend(INPUT_SHAPE.into_iter().map(Some));
        Self::new(shape)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SavedModelRequest {
    pub model_dir: String,
    pub input_signatures: Vec<TensorSignature>,
    pub polymorphic_shapes: Option<String>,
    pub with_gradient: bool,
    pub compile_model: bool,
}

impl SavedModelRequest {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.input_signatures.is_empty() {
            return Err(source_error(
                SourceErrorClass::ValueError,
                "At least one input_signature must be given",
            ));
        }
        if self.polymorphic_shapes.is_some() && self.input_signatures.len() > 1 {
            return Err(source_error(
                SourceErrorClass::ValueError,
                "For shape-polymorphic conversion a single input_signature is supported.",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SavedModelContract {
    pub model_dir: String,
    pub default_signature_name: &'static str,
    pub traced_signature_count: usize,
    pub with_gradient: bool,
    pub compile_model: bool,
    pub tensorflow_runtime_required: bool,
}

pub fn convert_and_save_model(request: SavedModelRequest) -> Result<SavedModelContract, CoreIrError> {
    request.validate()?;
    Ok(SavedModelContract {
        model_dir: request.model_dir,
        default_signature_name: DEFAULT_SERVING_SIGNATURE_NAME,
        traced_signature_count: request.input_signatures.len(),
        with_gradient: request.with_gradient,
        compile_model: request.compile_model,
        tensorflow_runtime_required: true,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReusableSavedModelWrapperContract {
    pub variable_count: usize,
    pub trainable_variable_count: usize,
    pub regularization_loss_count: usize,
}

impl ReusableSavedModelWrapperContract {
    pub const fn new(variable_count: usize, trainable_variable_count: usize) -> Self {
        Self { variable_count, trainable_variable_count, regularization_loss_count: 0 }
    }
}
