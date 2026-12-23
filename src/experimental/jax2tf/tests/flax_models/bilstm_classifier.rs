//! Contracts for the SST2 Bi-LSTM classifier fixture.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "bilstm_classifier";
pub const SYMBOLS: &[&str] = &[
    "sequence_mask", "flip_sequences", "WordDropout", "Embedder", "SimpleLSTM",
    "SimpleBiLSTM", "MLP", "KeysOnlyMlpAttention", "AttentionClassifier", "TextClassifier",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskContract {
    pub batch_size: usize,
    pub max_length: usize,
}

pub fn sequence_mask_contract(lengths: &[usize], max_length: usize) -> Result<MaskContract, CoreIrError> {
    if lengths.iter().any(|length| *length > max_length) {
        return Err(value_error("max_length must be >= max(lengths)"));
    }
    Ok(MaskContract { batch_size: lengths.len(), max_length })
}

pub fn flip_sequences_contract(
    input_shape: &[usize],
    lengths: &[usize],
) -> Result<Vec<usize>, CoreIrError> {
    if input_shape.len() != 2 || input_shape[0] != lengths.len() {
        return Err(value_error("inputs must have shape [batch_size, seq_length]"));
    }
    if lengths.iter().any(|length| *length > input_shape[1]) {
        return Err(value_error("sequence length exceeds the input width"));
    }
    Ok(input_shape.to_vec())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordDropout {
    pub dropout_rate: f32,
    pub unk_idx: i64,
    pub deterministic: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Embedder {
    pub vocab_size: usize,
    pub embedding_size: usize,
    pub frozen: bool,
    pub dropout_rate: f32,
    pub word_dropout_rate: f32,
    pub unk_idx: Option<i64>,
    pub deterministic: Option<bool>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SimpleLstm {
    pub hidden_size: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SimpleBiLstm {
    pub hidden_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mlp {
    pub hidden_size: usize,
    pub output_size: usize,
    pub dropout_rate: f32,
    pub output_bias: bool,
    pub deterministic: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionClassifier {
    pub hidden_size: usize,
    pub output_size: usize,
    pub dropout_rate: f32,
    pub deterministic: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextClassifier {
    pub embedding_size: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub output_size: usize,
    pub dropout_rate: f32,
    pub word_dropout_rate: f32,
    pub unk_idx: i64,
    pub deterministic: Option<bool>,
}

pub fn run(_model: TextClassifier) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.bilstm_classifier Flax runtime"))
}
