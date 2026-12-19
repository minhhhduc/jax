//! Port of `jax/_src/pallas/triton/`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TritonCompilerParams {
    pub num_warps: usize,
    pub num_stages: usize,
}
