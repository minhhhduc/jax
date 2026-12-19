//! Port of `jax/experimental/pallas/`.

pub use crate::pallas::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_shape: Vec<Option<usize>>,
}

pub mod ops;
pub mod triton;
