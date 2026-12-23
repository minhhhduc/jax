//! Contract facade for `docs/notebooks/shard_map.ipynb`.

pub use crate::_src::shard_map::{shard_map, ShardMap, ShardMapOptions};
pub use crate::_src::shard_map_notebook::*;

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "shard_map", "Mesh", "PartitionSpec", "psum", "pmean", "all_gather", "psum_scatter",
    "ppermute", "axis_index", "pcast", "jit", "grad", "remat",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub mesh_specs: bool,
    pub collectives: bool,
    pub vma_checks: bool,
    pub composed_transforms: bool,
    pub pipeline_descriptors: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        mesh_specs: true,
        collectives: true,
        vma_checks: true,
        composed_transforms: true,
        pipeline_descriptors: true,
    }
}
