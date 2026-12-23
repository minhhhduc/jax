//! Contract facade for `docs/notebooks/cute_dsl_jax.ipynb`.

pub use crate::_src::cute_dsl_jax_kernels::*;
pub use crate::_src::dtypes::DType;

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "cute.kernel", "cute.jit", "cutlass_call", "launch_vector_add", "launch_saxpy",
    "launch_relu", "launch_fused_bias_relu", "launch_gemm", "shard_map", "export",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub launch_descriptors: bool,
    pub shape_dtype_contracts: bool,
    pub static_scalar_params: bool,
    pub random_key_stream: bool,
    pub native_cuda_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        launch_descriptors: true,
        shape_dtype_contracts: true,
        static_scalar_params: true,
        random_key_stream: true,
        native_cuda_boundary: true,
    }
}
