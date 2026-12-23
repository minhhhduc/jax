//! Port of `jax/experimental/mosaic/gpu/__init__.py`.

pub mod constraints;
pub mod core;
pub mod dialect_lowering;
pub mod examples;
pub mod fragmented_array;
pub mod inference_utils;
pub mod launch_context;
pub mod layout_inference;
pub mod layouts;
pub mod mma;
pub mod mma_utils;
pub mod profiler;
pub mod tcgen05;
pub mod test_util;
pub mod utils;
pub mod wgmma;

// Public contract exports corresponding to `jax.experimental.mosaic.gpu`.
pub use crate::_src::pallas::mosaic_gpu::lowering::LoweringSemantics;
pub use core::{
    Barrier, ClusterBarrier, CollectiveDim, CtaBarrier, FWD_COMPAT_IR_VERSION, KernelArgument,
    TMEM, Union, artificial_shared_memory_limit, count_buffer_bytes,
    current_artificial_shared_memory_limit, is_single_process_multi_device_topology, mosaic_gpu_p,
    validate_kernel_arguments,
};
pub use dialect_lowering::{
    memref_transforms_from_transforms_attr, swizzle_from_transforms_attr, tile_offset, tile_strides,
};
pub use fragmented_array::{
    Rounding as FragmentedRounding, Tiling, Unreduced, WGSplatFragLayout, WGStridedFragLayout,
    tma_indices_4_layout, tma_indices_layout, tmem_native_layout, tmem_native_layout_default,
};
pub use launch_context::{
    AsyncCopyImplementation, CopyPartition, GlobalBroadcast, LaunchContext, MemRefTransform,
    OOBFillMode, Rounding, TileTransform, TransposeTransform, get_collective_metadata_size,
    is_tma_reduction_op_supported, tma_dma_type,
};
pub use layouts::{
    FragmentedLayout, LayoutAttr, LayoutKind, Replicated, SwizzlingMode, TransformAttr,
    TransformValue, WarpOrLaneDim, from_layout_attr, from_transform_attr, pprint_layout,
    splat_is_compatible_with_tiled, to_layout_attr, to_transform_attr,
};
pub use mma::{MmaLayouts, MmaWarpConfig, ptx_dtype_str};
pub use mma_utils::{Dim, SmemDescriptor, encode_addr, tiled_memref_shape};
pub use tcgen05::{TMEMLayout, create_instr_descriptor, tmem_default_layout};
pub use utils::{
    Arch, BLACKWELL, DebugScalarType, DynamicSlice, GpuAddressSpace, HOPPER, MultimemReductionOp,
    Partition, Partition1D, PtxValueType, RUBIN, ThreadSubset, ceil_div, ds,
    dump_to_file_or_stdout, get_contiguous_strides, is_memref_transposed, is_signed,
    ptx_constraint, reduce_shape, tile_shape, validate_debug_print,
};
