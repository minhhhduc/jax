//! Contract facade for the complete docs/pallas directory.

pub use crate::_src::core::{CoreIrError, SourceError};
pub use crate::_src::pallas::pallas_call::{
    validate_grid_spec_exclusivity, validate_mesh_grid_shape, PallasCallOptions,
};
pub use crate::_src::pallas::core::BufferCount;
pub use crate::pallas::{
    BlockDim, BlockSpec, Buffered, GridSpec, MemorySpace, RevisitMode,
};
pub use crate::pallas::{mosaic_gpu, tpu, tpu_sc};

pub const PALLAS_DOCS: &[&str] = &[
    "design/async_note.md",
    "design/design.md",
    "gpu/blackwell_matmul.md",
    "gpu/collective_matmul.md",
    "gpu/pipelining.md",
    "gpu/quickstart.md",
    "gpu/reference.md",
    "grid_blockspec.md",
    "pipelining.md",
    "refs.md",
    "tpu/core_map.md",
    "tpu/distributed.md",
    "tpu/fuser.md",
    "tpu/pipelining.md",
    "tpu/quickstart.md",
    "tpu/sparse.md",
    "tpu/sparsecore.md",
];

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "pallas_call",
    "BlockSpec",
    "GridSpec",
    "program_id",
    "num_programs",
    "pallas.mosaic_gpu.kernel",
    "pallas.mosaic_gpu.emit_pipeline",
    "pallas.tpu.emit_pipeline",
    "pallas.tpu.tpu_info",
    "pallas.tpu_sc",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DocsContract {
    pub grid_and_block_specs: bool,
    pub refs_and_memory_spaces: bool,
    pub async_operations: bool,
    pub software_pipelining: bool,
    pub gpu_pipeline_boundary: bool,
    pub tpu_pipeline_boundary: bool,
    pub sparse_prefetch: bool,
    pub sparsecore_boundary: bool,
}

pub const fn docs_contract() -> DocsContract {
    DocsContract {
        grid_and_block_specs: true,
        refs_and_memory_spaces: true,
        async_operations: true,
        software_pipelining: true,
        gpu_pipeline_boundary: true,
        tpu_pipeline_boundary: true,
        sparse_prefetch: true,
        sparsecore_boundary: true,
    }
}

pub fn grid_program_count(grid: &[usize]) -> Result<usize, SourceError> {
    PallasCallOptions::default()
        .with_grid(grid.to_vec())
        .total_programs()
}

pub fn block_spec(block_shape: &[usize], memory_space: MemorySpace) -> BlockSpec {
    BlockSpec::new(
        block_shape.iter().copied().map(BlockDim::blocked).collect(),
        Some(memory_space),
    )
}

pub fn validate_block_spec(
    spec: &BlockSpec,
    origin: &str,
    array_shape: &[usize],
) -> Result<(), CoreIrError> {
    spec.check_rank(origin, array_shape)
}

pub const fn native_boundaries() -> [&'static str; 4] {
    [
        "mosaic_gpu.emit_pipeline",
        "tpu.emit_pipeline",
        "tpu.async_remote_copy",
        "tpu_sc.sparsecore_kernel",
    ]
}
