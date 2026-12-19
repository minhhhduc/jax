//! Source translation of `jax/experimental/mosaic/gpu/launch_context.py`
//! (constants, TMA reduction ops, and attribute keys).

pub const TMA_DESCRIPTOR_BYTES: usize = 128;
pub const TMA_DESCRIPTOR_ALIGNMENT: usize = 64;
pub const HBM_ALIGNMENT: usize = 256;
pub const COLLECTIVE_METADATA_SIZE: usize = 4;
pub const MAX_BARRIER_SEMAPHORES: usize = 1024;
pub const MAX_COLLECTIVE_IDS: usize = 32;

pub const COLLECTIVE_ATTR: &str = "mosaic_gpu.collective_metadata_used";
pub const KERNEL_ARG_ID_ATTR: &str = "mosaic_gpu.from_kernel_arg_idx";
pub const ORIGINAL_KERNEL_ARG_ATTR: &str = "mosaic_gpu.original_kernel_arg";
pub const DEVICE_ID_ATTR: &str = "mosaic_gpu.device_id_load";
pub const USES_MULTIMEM_ATTR: &str = "mosaic_gpu.multimem_used";
pub const SYMMETRIC_MEMORY_ARGS_ATTR: &str = "mosaic_gpu.symmetric_memory_args";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchContext {
    pub grid: [usize; 3],
}

/// Exact translation of `_reduction_op_to_ptx`.
pub fn reduction_op_to_ptx(reduction_op: &str) -> &str {
    let len = reduction_op.len();
    if len > 3 {
        &reduction_op[len - 3..]
    } else {
        reduction_op
    }
}
