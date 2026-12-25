//! Port of `jax/pallas/tpu.py` (Mosaic TPU compiler params).

use crate::_src::core::CoreIrError;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TpuCompilerParams {
    pub vmem_limit_bytes: Option<u64>,
    pub dimension_semantics: Vec<String>,
}

pub type CompilerParams = TpuCompilerParams;

pub use crate::_src::pallas::einshape::einshape;
pub use crate::_src::pallas::mosaic::core::{
    AccMemorySpace, CoreType, DMASemaphore, GridDimensionSemantics, MemorySpace, SemaphoreType,
    SideEffectType, TensorCoreMesh,
};
pub use crate::_src::pallas::mosaic::helpers::{
    core_barrier, join_bits, pack_fp6, run_on_first_core, split_bits, sync_copy, unpack_fp6,
};
pub use crate::_src::pallas::mosaic::interpret::interpret_pallas_call::{
    force_tpu_interpret_mode, reset_tpu_interpret_mode_state, set_tpu_interpret_mode,
};
pub use crate::_src::pallas::mosaic::interpret::params::InterpretParams;
pub use crate::_src::pallas::mosaic::pipeline::{BufferType, BufferedRef, PipelineStep};
pub use crate::_src::pallas::mosaic::random::{sample_block, to_pallas_key};
pub use crate::_src::pallas::mosaic::tpu_info::{
    ChipVersion, Tiling, TpuInfo, get_tpu_info_for_chip,
};
pub use crate::_src::pallas::primitives::reciprocal;

#[allow(non_camel_case_types)]
pub type dma_semaphore = DMASemaphore;
pub type ACC = AccMemorySpace;

#[allow(non_upper_case_globals)]
pub const PARALLEL: GridDimensionSemantics = GridDimensionSemantics::Parallel;
#[allow(non_upper_case_globals)]
pub const CORE_PARALLEL: GridDimensionSemantics = GridDimensionSemantics::CoreParallel;
#[allow(non_upper_case_globals)]
pub const SUBCORE_PARALLEL: GridDimensionSemantics = GridDimensionSemantics::SubcoreParallel;
#[allow(non_upper_case_globals)]
pub const ARBITRARY: GridDimensionSemantics = GridDimensionSemantics::Arbitrary;
#[allow(non_upper_case_globals)]
pub const CMEM: MemorySpace = MemorySpace::Cmem;
#[allow(non_upper_case_globals)]
pub const SMEM: MemorySpace = MemorySpace::Smem;
#[allow(non_upper_case_globals)]
pub const VMEM: MemorySpace = MemorySpace::Vmem;
#[allow(non_upper_case_globals)]
pub const VMEM_SHARED: MemorySpace = MemorySpace::VmemShared;
#[allow(non_upper_case_globals)]
pub const HBM: MemorySpace = MemorySpace::Hbm;
#[allow(non_upper_case_globals)]
pub const SEMAPHORE: MemorySpace = MemorySpace::Semaphore;

pub const TPU_PUBLIC_EXPORTS: &[&str] = &[
    "ACC",
    "ARBITRARY",
    "BufferedRef",
    "BufferType",
    "CMEM",
    "ChipVersion",
    "CORE_PARALLEL",
    "CompilerParams",
    "CoreType",
    "GridDimensionSemantics",
    "HBM",
    "InterpretParams",
    "MemorySpace",
    "PARALLEL",
    "PrefetchScalarGridSpec",
    "PipelineStep",
    "SEMAPHORE",
    "SMEM",
    "SUBCORE_PARALLEL",
    "SemaphoreType",
    "SideEffectType",
    "TensorCoreMesh",
    "Tiling",
    "TpuInfo",
    "VMEM",
    "VMEM_SHARED",
    "annotate",
    "async_copy",
    "async_remote_copy",
    "bitcast",
    "conv",
    "core_barrier",
    "dma_semaphore",
    "einshape",
    "emit_pipeline",
    "emit_pipeline_with_allocations",
    "emit_pipeline_with_async_prefetch",
    "force_tpu_interpret_mode",
    "get_barrier_semaphore",
    "get_tpu_info",
    "get_tpu_info_for_chip",
    "has_memory_space",
    "is_tpu_device",
    "join_bits",
    "load",
    "LoweringException",
    "make_async_copy",
    "make_async_remote_copy",
    "matmul_acc_lhs",
    "matmul_lhs_fifo",
    "matmul_pop",
    "matmul_pop_fifo",
    "matmul_push_rhs",
    "pack_elementwise",
    "pack_fp6",
    "prng_random_bits",
    "prng_seed",
    "reciprocal",
    "request_p_state",
    "reset_tpu_interpret_mode_state",
    "roll",
    "run_on_first_core",
    "sample_block",
    "set_tpu_interpret_mode",
    "split_bits",
    "stateful_bernoulli",
    "stateful_bits",
    "stateful_normal",
    "stateful_uniform",
    "stochastic_round",
    "store",
    "sync_copy",
    "to_pallas_key",
    "touch",
    "trace_value",
    "unpack_elementwise",
    "unpack_fp6",
    "with_memory_space_constraint",
];

pub fn has_tpu_export(name: &str) -> bool {
    TPU_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
