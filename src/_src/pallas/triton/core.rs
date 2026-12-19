//! Full source translation of `jax/_src/pallas/triton/core.py`.

/// Compiler parameters for Triton.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompilerParams {
    /// The number of warps to use for the kernel (each warp has 32 threads).
    pub num_warps: Option<usize>,
    /// The number of stages for software pipelining loops.
    pub num_stages: Option<usize>,
}
