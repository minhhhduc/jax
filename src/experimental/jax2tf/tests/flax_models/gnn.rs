//! Contracts for the Jraph graph-network fixtures.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "gnn";
pub const SYMBOLS: &[&str] = &["add_graphs_tuples", "MLP", "GraphNet", "GraphConvNet"];

#[derive(Clone, Debug, PartialEq)]
pub struct MlpConfig {
    pub feature_sizes: Vec<usize>,
    pub dropout_rate: f32,
    pub deterministic: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GraphNetConfig {
    pub latent_size: usize,
    pub num_mlp_layers: usize,
    pub message_passing_steps: usize,
    pub output_globals_size: usize,
    pub dropout_rate: f32,
    pub skip_connections: bool,
    pub use_edge_model: bool,
    pub layer_norm: bool,
    pub deterministic: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GraphConvNetConfig {
    pub latent_size: usize,
    pub num_mlp_layers: usize,
    pub message_passing_steps: usize,
    pub output_globals_size: usize,
    pub dropout_rate: f32,
    pub skip_connections: bool,
    pub layer_norm: bool,
    pub deterministic: bool,
    pub pooling: &'static str,
}

pub fn validate_graph_config(
    latent_size: usize,
    num_mlp_layers: usize,
    message_passing_steps: usize,
    output_globals_size: usize,
) -> Result<(), CoreIrError> {
    if [latent_size, num_mlp_layers, message_passing_steps, output_globals_size]
        .into_iter()
        .any(|size| size == 0)
    {
        return Err(value_error("graph model sizes must be positive"));
    }
    Ok(())
}

pub fn run_graph_network() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.gnn Jraph/Flax runtime"))
}
