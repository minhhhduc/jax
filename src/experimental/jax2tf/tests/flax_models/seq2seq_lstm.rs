//! Contract for the Flax sequence-to-sequence LSTM fixture.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "seq2seq_lstm";
pub const SYMBOLS: &[&str] = &["EncoderLSTM", "Encoder", "DecoderLSTM", "Decoder", "Seq2seq"];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Seq2seqConfig {
    pub teacher_force: bool,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub eos_id: usize,
}

impl Seq2seqConfig {
    pub const fn new(teacher_force: bool, hidden_size: usize, vocab_size: usize) -> Self {
        Self { teacher_force, hidden_size, vocab_size, eos_id: 1 }
    }

    pub fn validate(self) -> Result<Self, CoreIrError> {
        if self.hidden_size == 0 || self.vocab_size == 0 || self.eos_id >= self.vocab_size {
            return Err(value_error("hidden_size and vocab_size must be positive and eos_id must be in the vocabulary"));
        }
        Ok(self)
    }
}

pub fn run(_config: Seq2seqConfig) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.seq2seq_lstm Flax runtime"))
}
