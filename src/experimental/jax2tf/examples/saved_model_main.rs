//! SavedModel example options and signature planning.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

use super::mnist_lib::{ModelKind, INPUT_SHAPE, TEST_BATCH_SIZE, TRAIN_BATCH_SIZE};
use super::saved_model_lib::{convert_and_save_model, SavedModelContract, SavedModelRequest, TensorSignature};

pub const DEFAULT_MODEL_PATH: &str = "/tmp/jax2tf/saved_models";
pub const DEFAULT_MODEL_VERSION: u32 = 1;
pub const DEFAULT_SERVING_BATCH_SIZE: i64 = 1;
pub const DEFAULT_NUM_EPOCHS: usize = 3;

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

pub fn validate_serving_batch_size(batch_size: i64) -> Result<(), CoreIrError> {
    if batch_size > 0 || batch_size == -1 {
        Ok(())
    } else {
        Err(source_error(
            SourceErrorClass::ValueError,
            "--serving_batch_size must be either -1 or a positive integer.",
        ))
    }
}

pub fn pick_model_class(name: &str) -> Result<ModelKind, CoreIrError> {
    ModelKind::parse(name)
}

pub fn model_description(model: ModelKind, with_classifier: bool) -> String {
    if with_classifier {
        model.name().to_owned()
    } else {
        format!("{} (features_only)", model.name())
    }
}

pub fn savedmodel_dir(
    model: ModelKind,
    with_classifier: bool,
    model_path: &str,
    version: u32,
    with_version: bool,
) -> String {
    let suffix = if with_classifier { "" } else { "_features" };
    let mut path = format!("{model_path}/{}{suffix}", model.name());
    if with_version {
        path.push('/');
        path.push_str(&version.to_string());
    }
    path
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SignaturePlan {
    pub input_signatures: Vec<TensorSignature>,
    pub polymorphic_shapes: Option<String>,
}

pub fn signature_plan(serving_batch_size: i64) -> Result<SignaturePlan, CoreIrError> {
    validate_serving_batch_size(serving_batch_size)?;
    if serving_batch_size == -1 {
        return Ok(SignaturePlan {
            input_signatures: vec![TensorSignature::mnist(None)],
            polymorphic_shapes: Some("(batch, ...)".to_owned()),
        });
    }
    Ok(SignaturePlan {
        input_signatures: vec![
            TensorSignature::mnist(Some(serving_batch_size as usize)),
            TensorSignature::mnist(Some(TRAIN_BATCH_SIZE)),
            TensorSignature::mnist(Some(TEST_BATCH_SIZE)),
        ],
        polymorphic_shapes: None,
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SavedModelOptions {
    pub model: ModelKind,
    pub model_classifier_layer: bool,
    pub model_path: String,
    pub model_version: u32,
    pub serving_batch_size: i64,
    pub num_epochs: usize,
    pub compile_model: bool,
    pub generate_model: bool,
}

impl Default for SavedModelOptions {
    fn default() -> Self {
        Self {
            model: ModelKind::Flax,
            model_classifier_layer: true,
            model_path: DEFAULT_MODEL_PATH.to_owned(),
            model_version: DEFAULT_MODEL_VERSION,
            serving_batch_size: DEFAULT_SERVING_BATCH_SIZE,
            num_epochs: DEFAULT_NUM_EPOCHS,
            compile_model: true,
            generate_model: true,
        }
    }
}

pub fn train_and_save_contract(options: &SavedModelOptions) -> Result<SavedModelContract, CoreIrError> {
    let plan = signature_plan(options.serving_batch_size)?;
    if options.num_epochs == 0 {
        return Err(source_error(SourceErrorClass::ValueError, "num_epochs must be at least 1"));
    }
    let request = SavedModelRequest {
        model_dir: savedmodel_dir(
            options.model,
            options.model_classifier_layer,
            &options.model_path,
            options.model_version,
            true,
        ),
        input_signatures: plan.input_signatures,
        polymorphic_shapes: plan.polymorphic_shapes,
        with_gradient: true,
        compile_model: options.compile_model,
    };
    if options.generate_model {
        convert_and_save_model(request)
    } else {
        request.validate()?;
        Ok(SavedModelContract {
            model_dir: request.model_dir,
            default_signature_name: super::saved_model_lib::DEFAULT_SERVING_SIGNATURE_NAME,
            traced_signature_count: request.input_signatures.len(),
            with_gradient: request.with_gradient,
            compile_model: request.compile_model,
            tensorflow_runtime_required: true,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcceleratorTolerances {
    pub atol: f64,
    pub rtol: f64,
}

pub fn tf_accelerator_and_tolerances(device_type: &str) -> Result<AcceleratorTolerances, CoreIrError> {
    match device_type {
        "TPU" | "GPU" => Ok(AcceleratorTolerances { atol: 1e-6, rtol: if device_type == "TPU" { 1e-6 } else { 1e-4 } }),
        "CPU" => Ok(AcceleratorTolerances { atol: 1e-5, rtol: 1e-5 }),
        other => Err(source_error(
            SourceErrorClass::RuntimeError,
            format!("Unrecognized tf_accelerator.device_type='{other}'"),
        )),
    }
}

pub const INPUT_SHAPE_WITHOUT_BATCH: [usize; 3] = INPUT_SHAPE;
