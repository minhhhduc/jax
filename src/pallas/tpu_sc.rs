//! Port of `jax/pallas/tpu_sc.py` (TPU SparseCore compiler params).

use crate::_src::core::CoreIrError;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TpuScCompilerParams {
    pub num_subcores: usize,
}

pub use crate::_src::pallas::mosaic::sc_core::{
    Indices, ScalarSubcoreMesh, VectorSubcoreMesh, get_sparse_core_info,
};

pub const TPU_SC_PUBLIC_EXPORTS: &[&str] = &[
    "Indices",
    "PackFormat",
    "ScalarSubcoreMesh",
    "SparseCorePushStreamWarning",
    "VectorSubcoreMesh",
    "addupdate",
    "addupdate_compressed",
    "addupdate_scatter",
    "all_reduce_ffs",
    "all_reduce_population_count",
    "bitcast",
    "cummax",
    "cumsum",
    "fetch_and_add",
    "get_sparse_core_info",
    "load_expanded",
    "load_gather",
    "pack",
    "parallel_loop",
    "scan_count",
    "slice_subcore_vmem_from_shared",
    "sort_key_val",
    "store_compressed",
    "store_scatter",
    "subcore_barrier",
    "unpack",
];

pub fn has_tpu_sc_export(name: &str) -> bool {
    TPU_SC_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
