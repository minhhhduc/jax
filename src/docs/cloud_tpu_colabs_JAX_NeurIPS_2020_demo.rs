//! Contract facade for `docs/cloud_tpu_colabs_JAX_NeurIPS_2020_demo.ipynb`.

pub use crate::docs::cloud_tpu_colabs_JAX_demo::{AxisName, AxisSizes, PmapCallContract, PmapOptions};
use crate::_src::core::CoreIrError;

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "random.key", "random.normal", "grad", "jit", "pmap", "lax.psum", "sharded_jit", "lax.conv",
];
pub const SHARDED_JIT_NATIVE_BOUNDARY: &str = "sharded_jit native lowering";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub autodiff: bool,
    pub staging: bool,
    pub pmap: bool,
    pub collectives: bool,
    pub convolution: bool,
    pub sharded_jit_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        autodiff: true,
        staging: true,
        pmap: true,
        collectives: true,
        convolution: true,
        sharded_jit_boundary: true,
    }
}

pub fn sharded_jit_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: SHARDED_JIT_NATIVE_BOUNDARY,
    }
}
