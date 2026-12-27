//! Contract-only descriptors for the Flax model fixtures.

pub(crate) use crate::_src::core::value_error;
use crate::_src::core::CoreIrError;

pub mod actor_critic;
pub mod bilstm_classifier;
pub mod cnn;
pub mod gnn;
pub mod resnet;
pub mod seq2seq_lstm;
pub mod transformer_lm1b;
pub mod transformer_nlp_seq;
pub mod transformer_wmt;
pub mod vae;


pub(crate) fn unsupported(module: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation: module }
}

pub const MODEL_FILES: &[&str] = &[
    "actor_critic",
    "bilstm_classifier",
    "cnn",
    "gnn",
    "resnet",
    "seq2seq_lstm",
    "transformer_lm1b",
    "transformer_nlp_seq",
    "transformer_wmt",
    "vae",
];

pub fn has_model_file(name: &str) -> bool {
    MODEL_FILES.contains(&name)
}
