//! Source translation of `jax/_src/pallas/fuser/block_spec.py`
//! (`BlockIndexTransform` and `STATEFUL_PRIMITIVES`).

/// Primitives considered stateful during block-spec propagation.
pub const STATEFUL_PRIMITIVES: [&str; 1] = ["dynamic_update_slice"];

/// Represents a block shape and optional memory space during block-spec propagation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockIndexTransform {
    pub block_shape: Option<Vec<Option<usize>>>,
    pub memory_space: Option<String>,
}
