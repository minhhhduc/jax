//! Contract facade for `docs/cloud_tpu_colabs_Pmap_Cookbook.ipynb`.

pub use crate::_src::lax::parallel::{validate_ppermute_pairs, AxisName, AxisSizes};
pub use crate::_src::pmap::{PmapCallContract, PmapOptions};
pub use crate::_src::shard_map_notebook::{ppermute_contract, psum_contract, CollectiveContract, NotebookCollective};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "pmap", "lax.psum", "lax.ppermute", "make_jaxpr", "grad", "vmap", "random.normal",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub pmap: bool,
    pub nested_pmap: bool,
    pub psum: bool,
    pub ppermute: bool,
    pub jaxpr: bool,
    pub autodiff: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        pmap: true,
        nested_pmap: true,
        psum: true,
        ppermute: true,
        jaxpr: true,
        autodiff: true,
    }
}

pub const fn nested_axis_names() -> [&'static str; 2] {
    ["rows", "cols"]
}
