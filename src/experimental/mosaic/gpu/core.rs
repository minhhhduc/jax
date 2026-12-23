//! Source translation of `jax/experimental/mosaic/gpu/core.py`
//! (IR version and shared memory limit guard).

use std::cell::Cell;
use std::sync::LazyLock;

use num_bigint::BigInt;

use crate::_src::core::{CoreIrError, Primitive, ShapedArray, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, itemsize_bits};
use crate::experimental::mosaic::gpu::launch_context::MAX_COLLECTIVE_IDS;
use crate::experimental::mosaic::gpu::tcgen05::{
    TMEM_EXCLUSIVE_MAX_COLS, TMEM_MAX_COLS, TMEMLayout,
};
use crate::experimental::mosaic::gpu::utils::{WARP_SIZE, WARPGROUP_SIZE};

pub const KERNEL_NAME: &str = "core";
/// Tracks the latest Mosaic GPU IR version with a monthly delay.
pub const FWD_COMPAT_IR_VERSION: usize = 9;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedMemoryConfig {
    pub artificial_limit: Option<usize>,
}

impl SharedMemoryConfig {
    pub fn with_limit(limit: usize) -> Self {
        Self {
            artificial_limit: Some(limit),
        }
    }
}

thread_local! {
    static ARTIFICIAL_SMEM_LIMIT: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Restores the previous artificial shared-memory bound when dropped.
pub struct ArtificialSharedMemoryLimitGuard {
    previous: Option<usize>,
}

impl Drop for ArtificialSharedMemoryLimitGuard {
    fn drop(&mut self) {
        ARTIFICIAL_SMEM_LIMIT.with(|limit| limit.set(self.previous));
    }
}

/// Temporarily cap the shared-memory limit used by front-end launch checks.
pub fn artificial_shared_memory_limit(limit: Option<usize>) -> ArtificialSharedMemoryLimitGuard {
    let previous = ARTIFICIAL_SMEM_LIMIT.with(|current| current.replace(limit));
    ArtificialSharedMemoryLimitGuard { previous }
}

pub fn current_artificial_shared_memory_limit() -> Option<usize> {
    ARTIFICIAL_SMEM_LIMIT.with(Cell::get)
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn zero_division_error() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ZeroDivisionError,
        "integer division or modulo by zero",
    ))
}

/// Source `_OPERANDS_MEMORY_SPACES_ATTR`.
pub const OPERANDS_MEMORY_SPACES_ATTR: &str = "operands_memory_spaces";
/// Source `_RESULTS_MEMORY_SPACES_ATTR`.
pub const RESULTS_MEMORY_SPACES_ATTR: &str = "results_memory_spaces";
/// Source `_COLLECTIVE_MEMORY_SPACE = 7`.
pub const COLLECTIVE_MEMORY_SPACE: usize = 7;

static MOSAIC_GPU_P: LazyLock<Primitive> = LazyLock::new(|| {
    let primitive = Primitive::new("mosaic_gpu_p");
    primitive.set_multiple_results(true);
    primitive
});

/// Source `mosaic_gpu_p` primitive (`multiple_results = True`).
pub fn mosaic_gpu_p() -> Primitive {
    MOSAIC_GPU_P.clone()
}

/// Source `_mosaic_gpu_abstract_eval`.
pub fn mosaic_gpu_abstract_eval(
    out_types: &[KernelArgument],
    inout_types: &[KernelArgument],
) -> Vec<ShapedArray> {
    out_types
        .iter()
        .chain(inout_types)
        .map(|arg| {
            ShapedArray::new(
                arg.shape.iter().copied().map(BigInt::from).collect(),
                arg.dtype,
                false,
            )
        })
        .collect()
}

/// Source `_memory_spaces_attr_value`.
pub fn memory_spaces_attr_value(indices: &[usize]) -> String {
    let entries: Vec<String> = indices
        .iter()
        .map(|index| format!("{index}:{COLLECTIVE_MEMORY_SPACE}"))
        .collect();
    format!("{{{}}}", entries.join(","))
}

/// Axis/sharding context inputs checked by `_mosaic_gpu_lowering_rule`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MosaicShardingContext {
    /// `SPMDAxisContext` with a concrete `Mesh` (`mesh.device_ids.ravel()`).
    SpmdMesh { device_ids: Vec<usize> },
    /// `SPMDAxisContext` with an `AbstractMesh` of `size`.
    SpmdAbstractMesh { size: usize },
    /// `ShardingContext` with `num_devices`.
    ShardingContext { num_devices: usize },
    /// Any other sharding context.
    Unsupported(String),
}

/// Pure multi-device mesh/context checks from `_mosaic_gpu_lowering_rule`.
pub fn validate_mosaic_sharding_context(
    axis_context: &MosaicShardingContext,
) -> Result<Vec<usize>, CoreIrError> {
    match axis_context {
        MosaicShardingContext::SpmdMesh { device_ids } => {
            if !device_ids.iter().copied().eq(0..device_ids.len()) {
                return Err(not_implemented(format!(
                    "Mosaic GPU only supports meshes with device ordering that follows row-major device ids. Got: {device_ids:?} device ids."
                )));
            }
            Ok(device_ids.clone())
        }
        MosaicShardingContext::SpmdAbstractMesh { size } => Ok((0..*size).collect()),
        MosaicShardingContext::ShardingContext { num_devices } => {
            if *num_devices != 1 {
                return Err(not_implemented(format!(
                    "Mosaic GPU only supports single-device meshes in ShardingContext. Got: {num_devices} devices."
                )));
            }
            Ok(Vec::new())
        }
        MosaicShardingContext::Unsupported(context) => Err(not_implemented(format!(
            "Unsupported sharding context: {context}"
        ))),
    }
}

/// Pure `inout_types` / `input_output_aliases` contract from `_mosaic_gpu_lowering_rule`.
pub fn resolve_input_output_aliases(
    num_inputs: usize,
    num_outputs: usize,
    num_inout_types: usize,
    input_output_aliases: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, CoreIrError> {
    if num_inout_types > 0 {
        if !input_output_aliases.is_empty() {
            return Err(value_error(
                "input_output_aliases and inout_types are mutually exclusive",
            ));
        }
        if num_inout_types > num_inputs || num_inout_types > num_outputs {
            return Err(value_error(format!(
                "inout_types length {num_inout_types} exceeds inputs ({num_inputs}) or outputs ({num_outputs})"
            )));
        }
        return Ok((0..num_inout_types)
            .map(|i| (num_inputs - 1 - i, num_outputs - 1 - i))
            .collect());
    }
    Ok(input_output_aliases.to_vec())
}

/// Pure `collective_id` bounds check from `_mosaic_gpu_lowering_rule`.
pub fn validate_collective_id(collective_id: Option<isize>) -> Result<Option<usize>, CoreIrError> {
    match collective_id {
        None => Ok(None),
        Some(id) if (0..MAX_COLLECTIVE_IDS as isize).contains(&id) => Ok(Some(id as usize)),
        Some(id) => Err(value_error(format!(
            "collective_id must be in [0, {MAX_COLLECTIVE_IDS}), got {id}"
        ))),
    }
}

/// Validated pure metadata produced before emitting the `mosaic_gpu_v2` custom call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MosaicLoweringContract {
    pub replica_ids: Vec<usize>,
    pub input_output_aliases: Vec<(usize, usize)>,
    pub collective_id: Option<usize>,
    pub operands_memory_spaces: Option<String>,
    pub results_memory_spaces: Option<String>,
}

/// Combined pure frontend validation from `_mosaic_gpu_lowering_rule`.
#[allow(clippy::too_many_arguments)]
pub fn validate_mosaic_gpu_lowering_contract(
    is_multi_device_module: bool,
    axis_context: Option<&MosaicShardingContext>,
    num_inputs: usize,
    num_out_types: usize,
    num_inout_types: usize,
    input_output_aliases: &[(usize, usize)],
    collective_id: Option<isize>,
    symmetric_memory_args: Option<&[bool]>,
) -> Result<MosaicLoweringContract, CoreIrError> {
    let replica_ids = if is_multi_device_module {
        let context = axis_context
            .ok_or_else(|| not_implemented("Unsupported sharding context: None"))?;
        validate_mosaic_sharding_context(context)?
    } else {
        Vec::new()
    };
    let num_outputs = num_out_types
        .checked_add(num_inout_types)
        .ok_or_else(|| overflow_error("output count exceeds usize"))?;
    let input_output_aliases = resolve_input_output_aliases(
        num_inputs,
        num_outputs,
        num_inout_types,
        input_output_aliases,
    )?;
    let collective_id = validate_collective_id(collective_id)?;
    let (operands_memory_spaces, results_memory_spaces) =
        if is_multi_device_module && let Some(flags) = symmetric_memory_args {
            let split = num_inputs.min(flags.len());
            let operand_indices: Vec<usize> = flags[..split]
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| s.then_some(i))
                .collect();
            let result_indices: Vec<usize> = flags[split..]
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| s.then_some(i))
                .collect();
            (
                (!operand_indices.is_empty()).then(|| memory_spaces_attr_value(&operand_indices)),
                (!result_indices.is_empty()).then(|| memory_spaces_attr_value(&result_indices)),
            )
        } else {
            (None, None)
        };
    Ok(MosaicLoweringContract {
        replica_ids,
        input_output_aliases,
        collective_id,
        operands_memory_spaces,
        results_memory_spaces,
    })
}

/// Source `Union`: an iteration order over heterogeneous members.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Union<T> {
    /// The members.
    pub members: Vec<T>,
}

impl<T> Union<T> {
    /// Iterate over the members.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.members.iter()
    }
}

/// Source `Barrier` (Mosaic GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Barrier {
    /// The arrival count.
    pub arrival_count: usize,
    /// The number of barriers.
    pub num_barriers: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
}

impl Barrier {
    /// Source `__post_init__`.
    pub fn new(
        arrival_count: usize,
        num_barriers: usize,
        orders_tensor_core: bool,
    ) -> Result<Self, CoreIrError> {
        if arrival_count < 1 {
            return Err(value_error(format!(
                "Arrival count must be at least 1, but got {arrival_count}"
            )));
        }
        Ok(Self {
            arrival_count,
            num_barriers,
            orders_tensor_core,
        })
    }
}

/// One collective dimension of a [`ClusterBarrier`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CollectiveDim {
    /// A single dimension.
    Dim(String),
    /// A sequence of dimensions.
    Dims(Vec<String>),
}

/// Source `ClusterBarrier` (Mosaic GPU).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClusterBarrier {
    /// The collective dimensions.
    pub collective_dims: Vec<CollectiveDim>,
    /// The arrival count.
    pub arrival_count: usize,
    /// The number of barriers.
    pub num_barriers: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
    /// Whether the leader tracks the barrier.
    pub leader_tracked: bool,
}

impl Default for ClusterBarrier {
    fn default() -> Self {
        Self {
            collective_dims: Vec::new(),
            arrival_count: 1,
            num_barriers: 1,
            orders_tensor_core: false,
            leader_tracked: false,
        }
    }
}

/// Source `CtaBarrier` (Mosaic GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtaBarrier {
    /// The arrival count.
    pub arrival_count: usize,
    /// The number of barriers.
    pub num_barriers: usize,
}

impl CtaBarrier {
    /// Source `__post_init__`.
    pub fn new(arrival_count: usize, num_barriers: usize) -> Result<Self, CoreIrError> {
        if arrival_count < 1 || !arrival_count.is_multiple_of(WARP_SIZE) {
            return Err(value_error(format!(
                "Arrival count must be a multiple of {WARP_SIZE}, but got {arrival_count}"
            )));
        }
        if num_barriers < 1 {
            return Err(value_error(format!(
                "Num barriers must be at least 1, but got {num_barriers}"
            )));
        }
        Ok(Self {
            arrival_count,
            num_barriers,
        })
    }
}

/// Source `TMEM`: tensor-memory allocation metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TMEM {
    /// The allocation shape.
    pub shape: (usize, usize),
    /// The element dtype.
    pub dtype: DType,
    /// The TMEM layout columns, when an explicit layout is used.
    pub layout_cols: Option<usize>,
    /// Whether the allocation is collective.
    pub collective: bool,
    /// The packing factor.
    pub packing: Option<usize>,
}

impl TMEM {
    /// Source `__post_init__`: layouts cannot be combined with packing, and
    /// layout type checks need the tcgen05 layout machinery.
    pub fn new(
        shape: (usize, usize),
        dtype: DType,
        layout_cols: Option<usize>,
        collective: bool,
        packing: Option<usize>,
    ) -> Result<Self, CoreIrError> {
        if layout_cols.is_some() {
            if packing.is_some() {
                return Err(value_error("Cannot specify both layout and packing"));
            }
            return Err(CoreIrError::UnsupportedProvider {
                operation: "mosaic_gpu.core.TMEM layout type check (tcgen05)",
            });
        }
        if packing == Some(0) {
            return Err(zero_division_error());
        }
        Ok(Self {
            shape,
            dtype,
            layout_cols,
            collective,
            packing,
        })
    }

    /// Source `TMEM.__post_init__` with an explicit [`TMEMLayout`]: delegates
    /// shape/bitwidth validation to [`TMEMLayout::check_type`] and rejects
    /// specifying both `layout` and `packing`.
    pub fn with_layout(
        shape: (usize, usize),
        dtype: DType,
        layout: &TMEMLayout,
        collective: bool,
        packing: Option<usize>,
    ) -> Result<Self, CoreIrError> {
        let bitwidth = usize::from(itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))?);
        if !bitwidth.is_power_of_two() {
            return Err(value_error(format!(
                "Only power of 2 bitwidths are supported, got: {bitwidth}"
            )));
        }
        layout.check_type(&[shape.0, shape.1], bitwidth)?;
        if packing.is_some() {
            return Err(value_error("Cannot specify both layout and packing"));
        }
        let cols = layout.cols_in_shape(&[shape.0, shape.1], bitwidth)?;
        Ok(Self {
            shape,
            dtype,
            layout_cols: Some(cols),
            collective,
            packing: None,
        })
    }
}

/// Source `_count_buffer_bytes`.
pub fn count_buffer_bytes(shape: &[usize], dtype: DType) -> Result<usize, CoreIrError> {
    let bits = usize::from(itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))?);
    let elements = shape.iter().try_fold(1usize, |elements, &dim| {
        elements
            .checked_mul(dim)
            .ok_or_else(|| overflow_error("buffer element count exceeds usize"))
    })?;
    let bits = elements
        .checked_mul(bits)
        .ok_or_else(|| overflow_error("buffer size exceeds usize"))?;
    Ok(bits / 8)
}

/// Shape/dtype facts used by the source `as_gpu_kernel` argument validator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelArgument {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl KernelArgument {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self {
            shape: shape.into(),
            dtype,
        }
    }
}

/// Validate kernel arguments before dispatching to the native Mosaic GPU path.
pub fn validate_kernel_arguments(
    expected_structure: &str,
    actual_structure: &str,
    expected: &[KernelArgument],
    actual: &[KernelArgument],
) -> Result<(), CoreIrError> {
    if expected_structure != actual_structure || expected.len() != actual.len() {
        return Err(value_error(format!(
            "Invalid argument structure: expected {expected_structure}, got {actual_structure}, (args={actual:?})"
        )));
    }
    for (expected, actual) in expected.iter().zip(actual) {
        if actual.shape != expected.shape {
            return Err(value_error(format!(
                "Argument shape mismatch: expected {:?}, got {:?}",
                expected.shape, actual.shape
            )));
        }
        if actual.dtype != expected.dtype {
            let hint = if actual.shape.is_empty() {
                format!(". Hint: cast the scalar to {} explicitly.", expected.dtype)
            } else {
                String::new()
            };
            return Err(value_error(format!(
                "Argument dtype mismatch: expected {}, got {}{hint}",
                expected.dtype, actual.dtype
            )));
        }
    }
    Ok(())
}

/// Source `is_single_process_multi_device_topology`: device-dependent.
pub fn is_single_process_multi_device_topology() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.is_single_process_multi_device_topology (devices)",
    }
}

/// A shared-memory allocation tree used by the size/count helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmemTree {
    /// A union of alternative allocations (the largest member is used).
    Union(Vec<SmemTree>),
    /// A barrier allocation.
    Barrier {
        /// Number of barriers.
        num_barriers: usize,
    },
    /// A cluster-barrier allocation.
    ClusterBarrier {
        /// Number of barriers.
        num_barriers: usize,
    },
    /// A CTA-barrier allocation (no shared-memory bytes).
    CtaBarrier {
        /// Number of barriers.
        num_barriers: usize,
    },
    /// A TMEM allocation (4 bytes for the address).
    Tmem,
    /// A shared-memory buffer.
    Buffer {
        /// The buffer shape.
        shape: Vec<usize>,
        /// The buffer dtype.
        dtype: DType,
    },
}

/// Source `_smem_tree_size`.
pub fn smem_tree_size(tree: &SmemTree) -> Result<usize, CoreIrError> {
    smem_tree_size_with(tree, 0)
}

fn smem_tree_size_with(
    tree: &SmemTree,
    current: usize,
) -> Result<usize, CoreIrError> {
    match tree {
        SmemTree::Union(members) => {
            let mut best = 0usize;
            for member in members {
                best = best.max(smem_tree_size(member)?);
            }
            current
                .checked_add(best)
                .ok_or_else(|| overflow_error("shared-memory tree size exceeds usize"))
        }
        SmemTree::Barrier { num_barriers } | SmemTree::ClusterBarrier { num_barriers } => {
            if current % crate::experimental::mosaic::gpu::utils::MBARRIER_BYTES != 0 {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::NotImplementedError,
                    format!(
                        "Misaligned barrier allocation. Expected smem size ({current} bytes) to be divisible by the size of the barrier: {} bytes.",
                        crate::experimental::mosaic::gpu::utils::MBARRIER_BYTES
                    ),
                )));
            }
            let bytes = num_barriers
                .checked_mul(crate::experimental::mosaic::gpu::utils::MBARRIER_BYTES)
                .ok_or_else(|| overflow_error("barrier allocation size exceeds usize"))?;
            current
                .checked_add(bytes)
                .ok_or_else(|| overflow_error("shared-memory tree size exceeds usize"))
        }
        SmemTree::CtaBarrier { .. } => Ok(current),
        SmemTree::Tmem => current
            .checked_add(4)
            .ok_or_else(|| overflow_error("shared-memory tree size exceeds usize")),
        SmemTree::Buffer { shape, dtype } => {
            current
                .checked_add(count_buffer_bytes(shape, *dtype)?)
                .ok_or_else(|| overflow_error("shared-memory tree size exceeds usize"))
        }
    }
}

/// Source `_cta_barrier_tree_count`.
pub fn cta_barrier_tree_count(tree: &SmemTree) -> usize {
    match tree {
        SmemTree::Union(members) => members
            .iter()
            .map(cta_barrier_tree_count)
            .max()
            .unwrap_or(0),
        SmemTree::CtaBarrier { num_barriers } => *num_barriers,
        _ => 0,
    }
}

/// Source `_is_known_multihost_mesh`: `None` stands for no mesh/non-Mesh, an
/// empty slice for an empty mesh; each tuple is
/// `(slice_index, logical_task_id, process_index)`.
pub fn is_known_multihost_mesh(
    device_tasks: Option<&[(usize, usize, usize)]>,
) -> bool {
    let Some(tasks) = device_tasks else {
        return false;
    };
    let mut unique: Vec<(usize, usize, usize)> = tasks.to_vec();
    unique.sort_unstable();
    unique.dedup();
    unique.len() > 1
}

/// Source `_TMEMDialectAlloc.alloc`'s column count: `shape[1] / packing`.
pub fn tmem_dialect_alloc_ncols(
    shape: (usize, usize),
    packing: usize,
) -> Result<usize, CoreIrError> {
    if packing == 0 {
        return Err(zero_division_error());
    }
    Ok(shape.1 / packing)
}

/// Source `_slice_smem`: both branches emit MLIR (`dialect.slice_smem` or
/// `memref.view`).
pub fn slice_smem_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu._slice_smem (MLIR slice/view)",
    }
}

/// Source `_cluster_arrive_relaxed_aligned` / `_cluster_wait_aligned`: inline
/// PTX (MLIR op).
pub fn cluster_barrier_ptx_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu cluster barrier inline PTX",
    }
}

/// Source `_launch` validation and shared-memory sizing.
#[allow(clippy::too_many_arguments)]
pub fn launch_checks(
    profiler_spec_present: bool,
    prof_buffer_present: bool,
    user_smem_bytes: usize,
    profiler_smem_bytes: usize,
    block: &[usize],
    max_smem_bytes: usize,
    grid: &[usize],
    cluster: &[usize],
) -> Result<usize, CoreIrError> {
    let _ = block;
    if profiler_spec_present != prof_buffer_present {
        return Err(value_error(
            "Both profiler_spec and maybe_prof_buffer must be specified or left unspecified.",
        ));
    }
    let smem_bytes = if profiler_spec_present {
        let align = 8usize;
        let profiler_start = user_smem_bytes
            .checked_add(align - 1)
            .ok_or_else(|| overflow_error("profiler shared-memory offset exceeds usize"))?
            & !(align - 1);
        profiler_start
            .checked_add(profiler_smem_bytes)
            .ok_or_else(|| overflow_error("profiler shared-memory size exceeds usize"))?
    } else {
        user_smem_bytes
    };
    let max_smem_bytes = current_artificial_shared_memory_limit()
        .map_or(max_smem_bytes, |limit| max_smem_bytes.min(limit));
    if smem_bytes > max_smem_bytes {
        return Err(value_error(format!(
            "Mosaic GPU kernel exceeds available shared memory: smem_bytes={smem_bytes} > max_smem_bytes={max_smem_bytes}"
        )));
    }
    let cluster_size = cluster.iter().try_fold(1usize, |size, &dim| {
        size.checked_mul(dim)
            .ok_or_else(|| overflow_error("cluster size exceeds usize"))
    })?;
    if cluster_size != 1 {
        if cluster.len() != 3 {
            return Err(value_error(format!("Clusters must be 3D. Got: {cluster:?}")));
        }
        if grid.len() != 3 {
            return Err(value_error(format!(
                "Grid must be 3D when clusters are specified. Got: {grid:?}"
            )));
        }
        for (index, (&grid_size, &cluster_size)) in
            grid.iter().zip(cluster).enumerate()
        {
            if cluster_size == 0 {
                // Python's `% 0` raises ZeroDivisionError at this boundary.
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ZeroDivisionError,
                    "Cluster dimensions must be positive",
                )));
            }
            if !grid_size.is_multiple_of(cluster_size) {
                let axis = ["x", "y", "z"][index.min(2)];
                return Err(value_error(format!(
                    "Grid dimension {axis} must be divisible by cluster dimension: {grid_size} % {cluster_size} != 0"
                )));
            }
        }
    }
    Ok(smem_bytes)
}

/// Source `_launch` CTA barrier limit check.
/// Returns `reserved_cta_barriers = 1 + num_warpgroups`.
pub fn check_launch_cta_barriers(
    block: &[usize],
    total_cta_barriers: usize,
) -> Result<usize, CoreIrError> {
    let block_size = block.iter().try_fold(1usize, |size, &dim| {
        size.checked_mul(dim)
            .ok_or_else(|| overflow_error("block size exceeds usize"))
    })?;
    let num_warpgroups = block_size / WARPGROUP_SIZE;
    let reserved_cta_barriers = 1usize
        .checked_add(num_warpgroups)
        .ok_or_else(|| overflow_error("reserved CTA barrier count exceeds usize"))?;
    let total = reserved_cta_barriers
        .checked_add(total_cta_barriers)
        .ok_or_else(|| overflow_error("CTA barrier count exceeds usize"))?;
    if total > 16 {
        let available = 16isize - reserved_cta_barriers as isize;
        return Err(value_error(format!(
            "Too many CTA barriers requested: {total_cta_barriers} requested, but only {available} available ({num_warpgroups} warpgroup barriers and 1 CTA-wide barrier reserved)."
        )));
    }
    Ok(reserved_cta_barriers)
}

/// One TMEM allocation record checked by [`check_launch_tmem_allocs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TmemAllocSpec {
    pub cols: usize,
    pub collective: bool,
}

/// Source `_launch` TMEM allocation checks: column limit, mixed collective/non-collective,
/// and even-cluster-size requirement for collective TMEM.
/// Returns `(cols_used, is_collective)`.
pub fn check_launch_tmem_allocs(
    allocs: &[TmemAllocSpec],
    cluster: &[usize],
    supports_expanded_columns: bool,
) -> Result<(usize, bool), CoreIrError> {
    if allocs.is_empty() {
        return Ok((0, false));
    }
    let cols_used = allocs.iter().try_fold(0usize, |sum, alloc| {
        sum.checked_add(alloc.cols)
            .ok_or_else(|| overflow_error("TMEM column count exceeds usize"))
    })?;
    let max_cols = if allocs.len() == 1 && supports_expanded_columns {
        TMEM_EXCLUSIVE_MAX_COLS
    } else {
        TMEM_MAX_COLS
    };
    if cols_used > max_cols {
        return Err(value_error(format!(
            "Total TMEM allocation exceeds memory limit. Requested {cols_used} columns which exceeds limit of {max_cols}."
        )));
    }
    let has_collective = allocs.iter().any(|alloc| alloc.collective);
    let has_non_collective = allocs.iter().any(|alloc| !alloc.collective);
    if has_collective && has_non_collective {
        return Err(value_error(
            "Can't mix collective and non-collective TMEM allocations within the same kernel.",
        ));
    }
    if has_collective {
        let cluster_size = cluster.iter().try_fold(1usize, |size, &dim| {
            size.checked_mul(dim)
                .ok_or_else(|| overflow_error("cluster size exceeds usize"))
        })?;
        if !cluster_size.is_multiple_of(2) {
            return Err(value_error(format!(
                "Collective TMEM allocations are only supported for clusters with an even number of blocks in them. Got cluster: {cluster:?}"
            )));
        }
    }
    Ok((cols_used, has_collective))
}
