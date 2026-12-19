//! Port of `jax/experimental/rnn.py` (RNN layer config metadata).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LstmConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub bidirectional: bool,
}
