//! Port of `jax/pallas/mosaic_gpu.py` (Mosaic GPU compiler params).

use crate::_src::core::CoreIrError;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MosaicGpuCompilerParams {
    pub num_stages: usize,
    pub dimension_semantics: Vec<String>,
}

pub type CompilerParams = MosaicGpuCompilerParams;

pub use crate::_src::pallas::core::BlockSpec;
pub use crate::_src::pallas::mosaic_gpu::core::{
    Barrier, ClusterBarrier, MemorySpace, PeerMemRef, RefUnion, SemaphoreType, SwizzleTransform,
    TilingTransform, TraceScope, WGMMAAccumulatorRef, alloc_semaphore, cluster_ref, im2col_ref,
    multicast_ref, remote_ref,
};
pub use crate::_src::pallas::mosaic_gpu::helpers::{
    NDLoopInfo, find_swizzle, format_tcgen05_sparse_metadata, planar_snake, warp_map,
};
pub use crate::_src::pallas::mosaic_gpu::interpret::params::{
    InterpretGPUParams, current_gpu_interpret_mode, force_gpu_interpret_mode,
    get_interpret_effects, set_gpu_interpret_mode,
};
pub use crate::_src::pallas::mosaic_gpu::lowering::LoweringSemantics;
pub use crate::_src::pallas::mosaic_gpu::primitives::{
    check_barrier_ref, check_is_ref, check_layout_mode, check_ref, set_max_registers_checks,
    wait_gmem_to_smem_checks, wait_smem_to_gmem_checks, wgmma_wait_checks,
};
pub use crate::_src::pallas::mosaic_gpu::torch::{
    ReturnOperand, TorchModulePlan, TorchOp, TorchOutputAlias, find_mgpu_call,
    mlir_to_torch_dtype_name, output_input_aliases, strip_torch_dtype_prefix,
    validate_single_main_func,
};
pub use crate::_src::state::types::Transform;
pub use crate::experimental::mosaic::gpu::fragmented_array::Tiling;
pub use crate::experimental::mosaic::gpu::launch_context::{CopyPartition, OOBFillMode};
pub use crate::experimental::mosaic::gpu::layouts::Replicated;

#[allow(non_upper_case_globals)]
pub const GMEM: MemorySpace = MemorySpace::Gmem;
#[allow(non_upper_case_globals)]
pub const SMEM: MemorySpace = MemorySpace::Smem;
#[allow(non_upper_case_globals)]
pub const TMEM: MemorySpace = MemorySpace::Tmem;
#[allow(non_upper_case_globals)]
pub const REGS: MemorySpace = MemorySpace::Regs;
pub type ACC = WGMMAAccumulatorRef;

pub const MOSAIC_GPU_PUBLIC_EXPORTS: &[&str] = &[
    "ACC",
    "Barrier",
    "BlockSpec",
    "ClusterBarrier",
    "CompilerParams",
    "CopyPartition",
    "GMEM",
    "InterpretGPUParams",
    "Layout",
    "LoweringSemantics",
    "MemorySpace",
    "Mesh",
    "NDLoopInfo",
    "OOBFillMode",
    "PeerMemRef",
    "REGS",
    "RefUnion",
    "Replicated",
    "SemaphoreType",
    "SemaphoreSignal",
    "ShapeDtypeStruct",
    "SMEM",
    "SwizzleTransform",
    "TMEM",
    "TMEMLayout",
    "Tiling",
    "TilingTransform",
    "TraceScope",
    "Transform",
    "TryClusterCancelResult",
    "WGMMAAccumulatorRef",
    "WarpMesh",
    "alloc_semaphore",
    "as_torch_kernel",
    "async_copy_scales_to_tmem",
    "async_copy_smem_to_tmem",
    "async_copy_sparse_metadata_to_tmem",
    "async_load_tmem",
    "async_prefetch",
    "async_store_smem",
    "async_store_tmem",
    "atomic_add",
    "atomic_and",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "atomic_xor",
    "barrier_arrive",
    "barrier_arrive_and_wait",
    "barrier_test",
    "barrier_wait",
    "broadcasted_iota",
    "cluster_ref",
    "commit_smem",
    "commit_smem_to_gmem_group",
    "commit_tmem",
    "copy_gmem_to_smem",
    "copy_smem_to_gmem",
    "dynamic_scheduling_loop",
    "emit_pipeline",
    "emit_pipeline_warp_specialized",
    "find_swizzle",
    "force_gpu_interpret_mode",
    "format_tcgen05_sparse_metadata",
    "get_barrier_semaphore",
    "griddepcontrol_launch_dependents",
    "griddepcontrol_wait",
    "im2col_ref",
    "inline_mgpu",
    "kernel",
    "layout_cast",
    "load",
    "max",
    "min",
    "mma",
    "multicast_ref",
    "multimem_load_reduce",
    "multimem_store",
    "nd_loop",
    "planar_snake",
    "print_layout",
    "prod",
    "query_cluster_cancel",
    "RefType",
    "remote_ref",
    "semaphore_signal",
    "semaphore_signal_multicast",
    "semaphore_signal_parallel",
    "semaphore_wait",
    "set_gpu_interpret_mode",
    "set_max_registers",
    "store",
    "sum",
    "tcgen05_commit_arrive",
    "tcgen05_mma",
    "try_cluster_cancel",
    "wait_gmem_to_smem",
    "wait_load_tmem",
    "wait_smem_to_gmem",
    "warp_map",
    "wgmma",
    "wgmma_accumulator_load",
    "wgmma_wait",
    "PipelinePipeline",
];

pub fn has_mosaic_gpu_export(name: &str) -> bool {
    MOSAIC_GPU_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
