//! Port of `jax/_src/pallas/core.py` (BlockSpec & MemorySpace metadata).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySpace {
    Any,
    Vmem,
    Smem,
    Hbm,
    Cmem,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_shape: Vec<Option<usize>>,
    pub memory_space: MemorySpace,
}

impl BlockSpec {
    pub fn new(block_shape: Vec<Option<usize>>, memory_space: MemorySpace) -> Self {
        Self {
            block_shape,
            memory_space,
        }
    }
}
