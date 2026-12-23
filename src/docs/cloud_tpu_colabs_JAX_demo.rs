//! Contract facade for `docs/cloud_tpu_colabs_JAX_demo.ipynb`.

pub use crate::_src::lax::parallel::{AxisName, AxisSizes};
pub use crate::_src::pmap::{PmapCallContract, PmapOptions};
pub use crate::random::KEY_SHAPE;

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "random.key", "random.normal", "grad", "jit", "vmap", "make_jaxpr", "pmap", "lax.psum",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub random_keys: bool,
    pub autodiff: bool,
    pub staging: bool,
    pub batching: bool,
    pub jaxpr: bool,
    pub pmap: bool,
    pub collectives: bool,
    pub static_arguments: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        random_keys: true,
        autodiff: true,
        staging: true,
        batching: true,
        jaxpr: true,
        pmap: true,
        collectives: true,
        static_arguments: true,
    }
}

pub fn pmap_contract(axis_name: impl Into<String>, axis_size: usize) -> Result<PmapCallContract, crate::_src::core::SourceError> {
    PmapOptions {
        axis_name: Some(axis_name.into()),
        axis_size: Some(axis_size),
        ..PmapOptions::default()
    }
    .call_contract(&[1], &[1], axis_size, 1)
}
