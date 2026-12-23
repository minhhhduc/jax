//! Contract for the sequence-tagging Transformer fixture.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "transformer_nlp_seq";
pub const SYMBOLS: &[&str] = &["TransformerConfig", "sinusoidal_init", "AddPositionEmbs", "MlpBlock", "Encoder1DBlock", "Transformer"];

#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub output_vocab_size: usize,
    pub emb_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub qkv_dim: usize,
    pub mlp_dim: usize,
    pub max_len: usize,
    pub dropout_rate: f32,
    pub attention_dropout_rate: f32,
}

impl TransformerConfig {
    pub fn new(vocab_size: usize, output_vocab_size: usize) -> Result<Self, CoreIrError> {
        let config = Self { vocab_size, output_vocab_size, emb_dim: 512, num_heads: 8, num_layers: 6, qkv_dim: 512, mlp_dim: 2048, max_len: 2048, dropout_rate: 0.3, attention_dropout_rate: 0.3 };
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), CoreIrError> {
        if [self.vocab_size, self.output_vocab_size, self.emb_dim, self.num_heads, self.num_layers, self.qkv_dim, self.mlp_dim, self.max_len].into_iter().any(|size| size == 0) {
            return Err(value_error("Transformer dimensions must be positive"));
        }
        Ok(())
    }
}

pub fn validate_input_rank(rank: usize) -> Result<(), CoreIrError> {
    if rank != 2 { return Err(value_error("inputs must have rank 2")); }
    Ok(())
}

pub fn run(_config: &TransformerConfig) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.transformer_nlp_seq Flax runtime"))
}
