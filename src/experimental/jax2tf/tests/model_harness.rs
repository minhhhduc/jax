//! Frontend model-harness contracts. Flax/JAX execution stays behind a provider.

use crate::_src::core::CoreIrError;

use super::flax_models::{unsupported, value_error};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSpec {
    pub shape: Vec<Option<usize>>,
    pub dtype: String,
}

impl TensorSpec {
    pub fn new(shape: impl Into<Vec<Option<usize>>>, dtype: impl Into<String>) -> Self {
        Self { shape: shape.into(), dtype: dtype.into() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelHarness {
    pub name: String,
    pub inputs: Vec<TensorSpec>,
    pub rtol: f64,
    pub polymorphic_shapes: Option<Vec<String>>,
    pub tensor_spec: Option<Vec<TensorSpec>>,
}

impl ModelHarness {
    pub fn new(
        name: impl Into<String>,
        inputs: Vec<TensorSpec>,
        rtol: f64,
        polymorphic_shapes: Option<Vec<String>>,
        tensor_spec: Option<Vec<TensorSpec>>,
    ) -> Result<Self, CoreIrError> {
        if polymorphic_shapes.is_some() != tensor_spec.is_some() {
            return Err(value_error("polymorphic_shapes and tensor_spec must be provided together"));
        }
        Ok(Self { name: name.into(), inputs, rtol, polymorphic_shapes, tensor_spec })
    }

    pub fn tf_input_signature(&self) -> &[TensorSpec] {
        self.tensor_spec.as_deref().unwrap_or(&self.inputs)
    }

    pub fn apply_with_vars(&self) -> Result<(), CoreIrError> {
        Err(unsupported("jax2tf.tests.model_harness model execution"))
    }
}

pub const MODEL_FAMILIES: &[&str] = &[
    "flax/actor_critic", "flax/bilstm", "flax/cnn", "flax/gnn", "flax/gnn_conv",
    "flax/resnet50", "flax/seq2seq_lstm", "flax/lm1b", "flax/nlp_seq", "flax/wmt", "flax/vae",
];

pub fn has_model_family(name: &str) -> bool { MODEL_FAMILIES.contains(&name) }

pub fn harness_name(base: &str, polymorphic_shape: Option<&str>) -> Result<String, CoreIrError> {
    if !has_model_family(base) { return Err(value_error(format!("Unknown model harness: {base}"))); }
    Ok(match polymorphic_shape {
        None => base.to_owned(),
        Some(shape) => format!("{base}_{}", shape.replace(['\'', '"', ','], "")),
    })
}

pub fn all_harness_names() -> Vec<String> {
    MODEL_FAMILIES.iter().map(|name| (*name).to_owned()).collect()
}
