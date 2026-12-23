//! Contract for the WMT encoder-decoder Transformer fixture.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "transformer_wmt";
pub const SYMBOLS: &[&str] = &["TransformerConfig", "shift_right", "sinusoidal_init", "AddPositionEmbs", "MlpBlock", "Encoder1DBlock", "EncoderDecoder1DBlock", "Encoder", "Decoder", "Transformer"];

#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub output_vocab_size: usize,
    pub share_embeddings: bool,
    pub logits_via_embedding: bool,
    pub emb_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub qkv_dim: usize,
    pub mlp_dim: usize,
    pub max_len: usize,
    pub dropout_rate: f32,
    pub attention_dropout_rate: f32,
    pub deterministic: bool,
    pub decode: bool,
}

impl TransformerConfig {
    pub fn new(vocab_size: usize, output_vocab_size: usize) -> Result<Self, CoreIrError> {
        let config = Self {
            vocab_size, output_vocab_size, share_embeddings: false, logits_via_embedding: false,
            emb_dim: 512, num_heads: 8, num_layers: 6, qkv_dim: 512, mlp_dim: 2048,
            max_len: 2048, dropout_rate: 0.1, attention_dropout_rate: 0.1,
            deterministic: false, decode: false,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), CoreIrError> {
        if [self.vocab_size, self.output_vocab_size, self.emb_dim, self.num_heads, self.num_layers, self.qkv_dim, self.mlp_dim, self.max_len].into_iter().any(|size| size == 0) {
            return Err(value_error("Transformer dimensions must be positive"));
        }
        if self.share_embeddings && self.vocab_size != self.output_vocab_size {
            return Err(value_error("can't share embedding with different vocab sizes."));
        }
        Ok(())
    }
}

pub fn shift_right_contract(rank: usize, axis: usize) -> Result<usize, CoreIrError> {
    if axis >= rank { return Err(value_error("axis is out of bounds")); }
    Ok(rank)
}

pub fn validate_encoder_decoder_ranks(input_rank: usize, target_rank: usize) -> Result<(), CoreIrError> {
    if input_rank != 2 || target_rank != 2 { return Err(value_error("inputs and targets must have rank 2")); }
    Ok(())
}

pub fn run(_config: &TransformerConfig) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.transformer_wmt Flax runtime"))
}
