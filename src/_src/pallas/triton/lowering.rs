//! Source translation of `jax/_src/pallas/triton/lowering.py`
//! (`BlockInfo` and `LoweringResult` descriptors).

/// Metadata describing a lowered Triton block operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    pub full_shape: Vec<usize>,
    pub start_indices_alignment: Vec<usize>,
    pub block_shape: Vec<Option<usize>>,
}

/// Summary descriptor returned by Triton lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringResult {
    pub name: String,
    pub grid: (usize, usize, usize),
    pub num_warps: usize,
    pub num_stages: usize,
}
