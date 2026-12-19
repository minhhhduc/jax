//! Port of `jax/pallas/tpu_sc.py` (TPU SparseCore compiler params).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TpuScCompilerParams {
    pub num_subcores: usize,
}
