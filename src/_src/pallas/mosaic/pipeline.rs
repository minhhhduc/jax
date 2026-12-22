//! Source translation of `jax/_src/pallas/mosaic/pipeline.py` (slice calculations).

use crate::_src::core::{CoreIrError, CoreIrValue, Jaxpr, SourceError, SourceErrorClass};
use crate::_src::pallas::core::{BlockDim, BlockSpec, MemorySpace as PallasMemorySpace};
use crate::_src::pallas::mosaic::core::{
    CoreType, GridDimensionSemantics, MemorySpace, MemorySpaceValue,
    memory_space_to_tpu_memory_space,
};
use crate::_src::pallas::utils::{align_to, cdiv_signed};
use crate::_src::tpu_info::Tiling;

pub const MODULE_NAME: &str = "pipeline";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn zero_division_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ZeroDivisionError,
        message,
    ))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicSlice {
    pub start: i64,
    pub size: i64,
}

/// Exact translation of `_create_blocked_slice` for concrete integer bounds.
pub fn create_blocked_slice(
    block_index: i64,
    block_size: i64,
    dim_size: i64,
    tiling: Option<i64>,
) -> Result<DynamicSlice, CoreIrError> {
    if block_size == 0 {
        return Err(zero_division_error("integer modulo by zero"));
    }
    let block_start = block_size
        .checked_mul(block_index)
        .ok_or_else(|| overflow_error("block slice start overflows int64"))?;
    let dim_rem = dim_size.rem_euclid(block_size);
    if dim_rem == 0 {
        return Ok(DynamicSlice {
            start: block_start,
            size: block_size,
        });
    }
    let Some(tiling) = tiling else {
        return Err(value_error(
            "If tiling is None, block_size must divide dim_size.",
        ));
    };
    if tiling == 0 {
        return Err(zero_division_error("integer modulo by zero"));
    }
    if block_size.rem_euclid(tiling) != 0 {
        return Err(value_error(format!(
            "Block size must divide tiling: block_size={block_size}, tiling={tiling}"
        )));
    }
    let num_blocks = cdiv_signed(dim_size, block_size)?;
    let is_last = block_index == num_blocks - 1;
    let rounded_size = if is_last {
        align_to(dim_rem, tiling)?
    } else {
        block_size
    };
    Ok(DynamicSlice {
        start: block_start,
        size: rounded_size,
    })
}

/// Exact translation of `_create_bounded_slice` for concrete integer bounds.
pub fn create_bounded_slice(
    slice_start: i64,
    slice_size: i64,
    block_size: i64,
    dim_size: i64,
    tiling: Option<i64>,
) -> Result<DynamicSlice, CoreIrError> {
    if let Some(t) = tiling
        && t == 0
    {
        return Err(zero_division_error("integer modulo by zero"));
    }
    if let Some(t) = tiling
        && block_size.rem_euclid(t) != 0
    {
        return Err(value_error(format!(
            "Block size must divide tiling: block_size={block_size}, tiling={t}"
        )));
    }
    let Some(tiling) = tiling else {
        return Ok(DynamicSlice {
            start: slice_start,
            size: slice_size,
        });
    };
    let end = slice_start
        .checked_add(slice_size)
        .ok_or_else(|| overflow_error("bounded slice end overflows int64"))?;
    let is_oob = end > dim_size;
    let remaining = dim_size
        .checked_sub(slice_start)
        .ok_or_else(|| overflow_error("bounded slice remainder overflows int64"))?;
    let rounded_size = if is_oob { remaining } else { slice_size };
    Ok(DynamicSlice {
        start: slice_start,
        size: align_to(rounded_size, tiling)?,
    })
}

// ---------------------------------------------------------------------------
// Buffer types and counts
// ---------------------------------------------------------------------------

/// Source `BufferType`: pipeline buffer semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferType {
    /// Inputs only.
    Input,
    /// Outputs only.
    Output,
    /// Both inputs and outputs.
    InputOutput,
    /// Manually managed buffers (deprecated in the source).
    Manual,
}

impl BufferType {
    /// Source `is_input`.
    pub const fn is_input(self) -> bool {
        matches!(self, Self::Input | Self::InputOutput)
    }

    /// Source `is_output`.
    pub const fn is_output(self) -> bool {
        matches!(self, Self::Output | Self::InputOutput)
    }

    /// Source deprecation key raised on `BufferType.MANUAL` access.
    pub const fn manual_deprecation_key(self) -> Option<&'static str> {
        match self {
            Self::Manual => Some("jax-pallas-buffertype-manual"),
            _ => None,
        }
    }
}

impl std::fmt::Display for BufferType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Input => "BufferType.INPUT",
            Self::Output => "BufferType.OUTPUT",
            Self::InputOutput => "BufferType.INPUT_OUTPUT",
            Self::Manual => "BufferType.MANUAL",
        })
    }
}

/// Source `buffer_count`: an int or an `(in, out)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferCount {
    /// A single count.
    Int(usize),
    /// An `(in, out)` pair (input_output buffers only).
    Pair((usize, usize)),
}

impl std::fmt::Display for BufferCount {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int(count) => write!(formatter, "{count}"),
            Self::Pair((input, output)) => write!(formatter, "({input}, {output})"),
        }
    }
}

/// Source `_normalize_buffer_count`.
pub fn normalize_buffer_count(
    buffer_count: BufferCount,
    buffer_type: BufferType,
) -> Result<(usize, usize), CoreIrError> {
    if !buffer_type.is_input() && !buffer_type.is_output() {
        return Err(value_error(format!(
            "Cannot infer buffer counts for {buffer_type}."
        )));
    }
    let counts = match (buffer_count, buffer_type) {
        (BufferCount::Int(count), BufferType::InputOutput) => (count, 1),
        (BufferCount::Int(count), _) => (
            if buffer_type.is_input() { count } else { 0 },
            if buffer_type.is_output() { count } else { 0 },
        ),
        (BufferCount::Pair(pair), BufferType::InputOutput) => pair,
        _ => {
            return Err(value_error(format!(
                "buffer_count must be a static int, or a static (in, out) pair of ints for input_output buffers; got {buffer_count} for {buffer_type}"
            )));
        }
    };
    let (in_count, out_count) = counts;
    if (buffer_type.is_input() && in_count < 1) || (buffer_type.is_output() && out_count < 1) {
        return Err(value_error(format!(
            "buffer_count must be at least 1, got {buffer_count}"
        )));
    }
    Ok((in_count, out_count))
}

/// Source `_total_buffer_count`.
pub fn total_buffer_count(in_count: usize, out_count: usize, buffer_type: BufferType) -> usize {
    in_count + out_count - usize::from(buffer_type == BufferType::InputOutput)
}

/// Source `_get_block_shape`: the block shape without squeezed axes.
pub fn get_block_shape(spec: &BlockSpec) -> Result<Vec<usize>, CoreIrError> {
    let Some(block_shape) = spec.block_shape.as_ref() else {
        return Err(value_error("Block shape must be specified."));
    };
    Ok(block_shape
        .iter()
        .filter(|dim| !matches!(dim, BlockDim::Squeezed))
        .map(|dim| dim.block_size())
        .collect())
}

/// Source `_buffer_memory_space`: the buffer memory space for the TC core.
pub fn buffer_memory_space(
    spec_memory_space: Option<&MemorySpaceValue>,
) -> Result<MemorySpaceValue, CoreIrError> {
    let spec_memory_space = match spec_memory_space {
        None => MemorySpaceValue::Mosaic(MemorySpace::Vmem),
        Some(space) => space.clone(),
    };
    memory_space_to_tpu_memory_space(&spec_memory_space, CoreType::Tc)
}

/// Source `_window_aliases_source`.
pub fn window_aliases_source(
    spec_memory_space: Option<&MemorySpaceValue>,
    source_memory_space: &MemorySpaceValue,
) -> Result<bool, CoreIrError> {
    let buffer_space = buffer_memory_space(spec_memory_space)?;
    Ok(
        matches!(buffer_space, MemorySpaceValue::Mosaic(MemorySpace::Hbm))
            || &buffer_space == source_memory_space,
    )
}

// ---------------------------------------------------------------------------
// Dynamic index arithmetic
// ---------------------------------------------------------------------------

/// A grid dimension or index component: statically known or dynamic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridDim {
    /// A statically known value.
    Static(usize),
    /// A value only known while tracing.
    Dynamic,
}

/// The static subset of a source slice (`jax.ds`/`pl.ds`) index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceIndex {
    /// Slice start.
    pub start: Option<i64>,
    /// Slice size.
    pub size: Option<i64>,
    /// Slice stride.
    pub stride: Option<i64>,
}

/// Source `_or`, with `None` carrying the dynamic case.
pub fn or(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), other) | (other, Some(false)) => other,
        _ => None,
    }
}

fn differ(x: Option<i64>, y: Option<i64>) -> Option<bool> {
    match (x, y) {
        (Some(x), Some(y)) => Some(x != y),
        _ => None,
    }
}

/// Source `_tuples_differ` for one slice component triple.
pub fn slices_differ(x: &SliceIndex, y: &SliceIndex) -> Option<bool> {
    or(
        or(differ(x.start, y.start), differ(x.size, y.size)),
        differ(x.stride, y.stride),
    )
}

/// Source `_tuples_differ`: dynamic index-tuple comparison.
pub fn tuples_differ(xs: &[SliceIndex], ys: &[SliceIndex]) -> Option<bool> {
    xs.iter()
        .zip(ys)
        .fold(Some(false), |acc, (x, y)| or(acc, slices_differ(x, y)))
}

/// Source `_tuple_all_binop` with `<`.
pub fn tuple_lt(xs: &[Option<i64>], ys: &[Option<i64>]) -> Option<bool> {
    xs.iter().zip(ys).fold(Some(true), |acc, (x, y)| {
        let lt = match (x, y) {
            (Some(x), Some(y)) => Some(x < y),
            _ => None,
        };
        match (acc, lt) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        }
    })
}

fn select(cond: Option<bool>, if_true: GridDim, if_false: GridDim) -> GridDim {
    match cond {
        Some(true) => if_true,
        Some(false) => if_false,
        None => GridDim::Dynamic,
    }
}

fn increment(value: GridDim, delta: isize) -> GridDim {
    match value {
        GridDim::Static(value) => GridDim::Static(value.wrapping_add_signed(delta)),
        GridDim::Dynamic => GridDim::Dynamic,
    }
}

fn equals(left: GridDim, right: GridDim) -> Option<bool> {
    match (left, right) {
        (GridDim::Static(left), GridDim::Static(right)) => Some(left == right),
        _ => None,
    }
}

/// Source `_filter_indices`: unit grid dimensions always index zero.
pub fn filter_indices(indices: &[GridDim], grid: &[GridDim]) -> Vec<GridDim> {
    indices
        .iter()
        .zip(grid)
        .map(|(index, dim)| {
            if *dim == GridDim::Static(1) {
                GridDim::Static(0)
            } else {
                *index
            }
        })
        .collect()
}

/// Source `_next_index`: increments the grid indices by one.
pub fn next_index(indices: &[GridDim], grid: &[GridDim], allow_overflow: bool) -> Vec<GridDim> {
    let mut out = Vec::with_capacity(indices.len());
    let mut carry: Option<bool> = Some(true);
    for (position, (index, dim)) in indices.iter().zip(grid).rev().enumerate() {
        let inc = select(carry, increment(*index, 1), *index);
        carry = if allow_overflow && position == grid.len() - 1 {
            Some(false)
        } else {
            equals(inc, *dim)
        };
        out.push(select(carry, GridDim::Static(0), inc));
    }
    out.reverse();
    if allow_overflow {
        out
    } else {
        filter_indices(&out, grid)
    }
}

/// Source `_prev_index`: decrements the grid indices by one.
pub fn prev_index(indices: &[GridDim], grid: &[GridDim]) -> Vec<GridDim> {
    let mut out = Vec::with_capacity(indices.len());
    let mut borrow: Option<bool> = Some(true);
    for (index, dim) in indices.iter().zip(grid).rev() {
        let dec = select(borrow, decrement(*index), *index);
        borrow = equals(dec, GridDim::Static(usize::MAX)); // `dec == -1`
        out.push(select(borrow, decrement(*dim), dec));
    }
    out.reverse();
    filter_indices(&out, grid)
}

fn decrement(value: GridDim) -> GridDim {
    match value {
        GridDim::Static(0) => GridDim::Static(usize::MAX),
        GridDim::Static(value) => GridDim::Static(value - 1),
        GridDim::Dynamic => GridDim::Dynamic,
    }
}

/// Source `_filter_specs_and_refs`: drops unwindowed specs and their refs.
pub fn filter_specs_and_refs<T: Clone>(
    specs: &[Option<BlockSpec>],
    refs: &[T],
) -> (Vec<Option<BlockSpec>>, Vec<Option<T>>) {
    let kept = specs.iter().map(|spec| spec.clone()).collect();
    let filtered = refs
        .iter()
        .zip(specs)
        .map(|(item, spec)| spec.as_ref().map(|_| item.clone()))
        .collect();
    (kept, filtered)
}

/// The result of [`partition_grid`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionedGrid {
    /// The per-core grid.
    pub grid: Vec<GridDim>,
    /// The per-core grid offsets.
    pub offsets: Vec<GridDim>,
}

/// Source `_partition_grid`: distributes the grid over cores.
pub fn partition_grid(
    grid: &[GridDim],
    dimension_semantics: Option<&[crate::_src::pallas::mosaic::core::GridDimensionSemantics]>,
    num_cores: Option<GridDim>,
    core_id: Option<GridDim>,
) -> Result<PartitionedGrid, CoreIrError> {
    use crate::_src::pallas::mosaic::core::GridDimensionSemantics;

    if num_cores.is_some() != core_id.is_some() {
        return Err(value_error(
            "Either both num_cores and core_id should be provided, or neither.",
        ));
    }
    let (Some(num_cores), Some(core_id)) = (num_cores, core_id) else {
        return Ok(PartitionedGrid {
            grid: grid.to_vec(),
            offsets: vec![GridDim::Static(0); grid.len()],
        });
    };
    let GridDim::Static(num_cores) = num_cores else {
        return Err(not_implemented(
            "Cannot partition grid over dynamic number of cores.",
        ));
    };
    if num_cores == 1 {
        return Ok(PartitionedGrid {
            grid: grid.to_vec(),
            offsets: vec![GridDim::Static(0); grid.len()],
        });
    }
    let semantics = match dimension_semantics {
        Some(semantics) => semantics.to_vec(),
        None => vec![GridDimensionSemantics::Arbitrary; grid.len()],
    };
    if semantics.len() != grid.len() {
        return Err(value_error(
            "dimension_semantics must be the same length as grid.",
        ));
    }
    let parallel_dimensions: Vec<usize> = semantics
        .iter()
        .enumerate()
        .filter(|(_, semantics)| **semantics == GridDimensionSemantics::Parallel)
        .map(|(index, _)| index)
        .collect();
    if parallel_dimensions.is_empty() {
        return Err(not_implemented(format!(
            "Cannot partition over cores without parallel grid dimensions: dimension_semantics={semantics:?}"
        )));
    }
    let divisible_dimensions: Vec<usize> = parallel_dimensions
        .iter()
        .copied()
        .filter(|&index| match grid[index] {
            GridDim::Static(size) => size % num_cores == 0,
            GridDim::Dynamic => false,
        })
        .collect();
    if let Some(&first_divisible_dimension) = divisible_dimensions.first() {
        let GridDim::Static(size) = grid[first_divisible_dimension] else {
            unreachable!("divisible dimensions are static");
        };
        let partitioned_dim_size = size / num_cores;
        let partitioned_dim_offset = match core_id {
            GridDim::Static(core_id) => GridDim::Static(core_id * partitioned_dim_size),
            GridDim::Dynamic => GridDim::Dynamic,
        };
        let mut new_grid = grid.to_vec();
        new_grid[first_divisible_dimension] = GridDim::Static(partitioned_dim_size);
        let mut offsets = vec![GridDim::Static(0); grid.len()];
        offsets[first_divisible_dimension] = partitioned_dim_offset;
        return Ok(PartitionedGrid {
            grid: new_grid,
            offsets,
        });
    }

    let dynamic_dims: Vec<usize> = parallel_dimensions
        .iter()
        .copied()
        .filter(|&index| grid[index] == GridDim::Dynamic)
        .collect();
    let static_dims: Vec<usize> = parallel_dimensions
        .iter()
        .copied()
        .filter(|&index| matches!(grid[index], GridDim::Static(_)))
        .collect();
    if dynamic_dims.len() > 1 {
        return Err(not_implemented(format!(
            "Cannot partition over multiple dynamic parallel dimensions: grid={grid:?}"
        )));
    }
    let partition_dimension =
        if let (Some(&dynamic), true) = (dynamic_dims.first(), static_dims.is_empty()) {
            dynamic
        } else {
            let largest = static_dims
                .iter()
                .map(|&index| match grid[index] {
                    GridDim::Static(size) => size,
                    GridDim::Dynamic => unreachable!("static dimensions are static"),
                })
                .max()
                .expect("a static parallel dimension exists");
            *static_dims
                .iter()
                .find(|&&index| grid[index] == GridDim::Static(largest))
                .expect("the largest dimension is listed")
        };

    let (base_num_iters, rem) = match grid[partition_dimension] {
        GridDim::Static(size) => (size / num_cores, size % num_cores),
        GridDim::Dynamic => {
            let mut new_grid = grid.to_vec();
            new_grid[partition_dimension] = GridDim::Dynamic;
            let mut offsets = vec![GridDim::Static(0); grid.len()];
            offsets[partition_dimension] = GridDim::Dynamic;
            return Ok(PartitionedGrid {
                grid: new_grid,
                offsets,
            });
        }
    };
    let (num_iters, grid_offset) = match core_id {
        GridDim::Static(core_id) => {
            let num_iters = if core_id < rem {
                base_num_iters + 1
            } else {
                base_num_iters
            };
            let grid_offset = if core_id < rem {
                core_id * num_iters
            } else {
                core_id * base_num_iters + rem
            };
            (GridDim::Static(num_iters), GridDim::Static(grid_offset))
        }
        GridDim::Dynamic => (GridDim::Dynamic, GridDim::Dynamic),
    };
    let mut new_grid = grid.to_vec();
    new_grid[partition_dimension] = num_iters;
    let mut offsets = vec![GridDim::Static(0); grid.len()];
    offsets[partition_dimension] = grid_offset;
    Ok(PartitionedGrid {
        grid: new_grid,
        offsets,
    })
}

// ---------------------------------------------------------------------------
// Buffered refs
// ---------------------------------------------------------------------------

use crate::_src::pallas::core::IndexMapFunc;

/// Source `BufferedRefBase`: the metadata interface shared by buffered refs.
pub trait BufferedRefBase {
    /// Source `spec`.
    fn spec(&self) -> &BlockSpec;

    /// Source `buffer_type`.
    fn buffer_type(&self) -> BufferType;

    /// Source `in_buffer_count`.
    fn in_buffer_count(&self) -> usize {
        0
    }

    /// Source `out_buffer_count`.
    fn out_buffer_count(&self) -> usize {
        0
    }

    /// Source `is_buffered`.
    fn is_buffered(&self) -> bool {
        false
    }

    /// Source `is_input`.
    fn is_input(&self) -> bool {
        self.buffer_type().is_input()
    }

    /// Source `is_output`.
    fn is_output(&self) -> bool {
        self.buffer_type().is_output()
    }

    /// Source `is_input_output`.
    fn is_input_output(&self) -> bool {
        self.buffer_type() == BufferType::InputOutput
    }

    /// Source `is_manual`.
    fn is_manual(&self) -> bool {
        self.buffer_type() == BufferType::Manual
    }

    /// Source `is_trivial_windowing`.
    fn is_trivial_windowing(&self) -> bool {
        false
    }

    /// Source `prefetched_count`.
    fn prefetched_count(&self) -> usize {
        0
    }

    /// Source `await_prefetch`.
    fn await_prefetch(&self) -> bool {
        false
    }

    /// Source `block_shape`.
    fn block_shape(&self) -> Option<&[BlockDim]> {
        self.spec().block_shape.as_deref()
    }

    /// Source `has_indirect`: whether any block dimension is indirect.
    fn has_indirect(&self) -> bool {
        self.block_shape().is_some_and(|block_shape| {
            block_shape
                .iter()
                .any(|dim| matches!(dim, BlockDim::Indirect(_)))
        })
    }

    /// Source `compute_index`.
    fn compute_index(&self) -> Option<&IndexMapFunc> {
        self.spec().index_map.as_ref()
    }

    /// Source `bind_existing_ref`: the base ref aliases itself.
    fn bind_existing_ref(&self) -> &Self
    where
        Self: Sized,
    {
        self
    }
}

/// Source `_to_window_slice`: window slices start at zero for every
/// non-squeezed block dimension.
pub fn to_window_slice(dma_slice: &[DynamicSlice], block_shape: &[BlockDim]) -> Vec<DynamicSlice> {
    dma_slice
        .iter()
        .zip(block_shape)
        .filter(|(_, dim)| !matches!(dim, BlockDim::Squeezed))
        .map(|(slice, _)| DynamicSlice {
            start: 0,
            size: slice.size,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// BufferedRef
// ---------------------------------------------------------------------------

/// The computed, allocation-free part of `BufferedRef.create`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferedRefPlan {
    /// Whether the buffer aliases the source ref (no pipeline slots).
    pub aliases_source: bool,
    /// Input slots.
    pub in_buffer_count: usize,
    /// Output slots.
    pub out_buffer_count: usize,
    /// Pipeline grid rank (set only for lookahead buffers).
    pub grid_rank: Option<usize>,
    /// Shape of the allocated window buffer, when one is needed.
    pub window_shape: Option<Vec<usize>>,
    /// Whether input semaphores are needed.
    pub needs_input_semaphores: bool,
    /// Whether output semaphores are needed.
    pub needs_output_semaphores: bool,
    /// The assumed tiling.
    pub tiling: Option<Tiling>,
    /// Whether the window covers the whole array.
    pub is_trivial_windowing: bool,
    /// Number of prefetched slots.
    pub prefetched_count: usize,
}

/// Source `BufferedRef.create` without the ref/semaphore allocations.
#[allow(clippy::too_many_arguments)]
pub fn plan_buffered_ref(
    spec: &BlockSpec,
    ty_shape: &[usize],
    buffer_type: BufferType,
    buffer_count: BufferCount,
    grid_rank: Option<usize>,
    use_lookahead: bool,
    source_memory_space: &MemorySpaceValue,
    tiling: Option<Tiling>,
    is_trivial_windowing: bool,
    prefetched_count: usize,
) -> Result<BufferedRefPlan, CoreIrError> {
    use crate::_src::pallas::mosaic::core::MemorySpace::Hbm;

    let spec_space = spec
        .memory_space
        .map(|space| MemorySpaceValue::Pallas(space));
    let buffer_memory_space = buffer_memory_space(spec_space.as_ref())?;
    if !matches!(
        buffer_memory_space,
        MemorySpaceValue::Mosaic(MemorySpace::Smem | MemorySpace::Vmem | MemorySpace::Hbm)
    ) {
        return Err(value_error(format!(
            "Unsupported buffer memory space: {buffer_memory_space:?}"
        )));
    }
    let (in_buffer_count, out_buffer_count) = normalize_buffer_count(buffer_count, buffer_type)?;
    if use_lookahead && in_buffer_count < 2 {
        return Err(value_error(format!(
            "use_lookahead=True requires input buffer_count >= 2, got buffer_count={buffer_count} for {buffer_type}."
        )));
    }
    if window_aliases_source(spec_space.as_ref(), source_memory_space)? {
        if buffer_memory_space == MemorySpaceValue::Mosaic(Hbm)
            && !matches!(
                source_memory_space,
                MemorySpaceValue::None
                    | MemorySpaceValue::Pallas(PallasMemorySpace::Any)
                    | MemorySpaceValue::Mosaic(Hbm)
            )
        {
            return Err(value_error(format!(
                "You cannot request HBM block spec for a non-HBM source for spec={spec:?} and source_memory_space={source_memory_space:?}"
            )));
        }
        return Ok(BufferedRefPlan {
            aliases_source: true,
            in_buffer_count: 0,
            out_buffer_count: 0,
            grid_rank: None,
            window_shape: None,
            needs_input_semaphores: false,
            needs_output_semaphores: false,
            tiling: None,
            is_trivial_windowing,
            prefetched_count,
        });
    }
    if use_lookahead && grid_rank.is_none() {
        return Err(value_error(
            "grid_rank must be specified when use_lookahead is True.",
        ));
    }
    let total = total_buffer_count(in_buffer_count, out_buffer_count, buffer_type);
    let window_shape = if is_trivial_windowing {
        Some(ty_shape.to_vec())
    } else {
        let block_shape = get_block_shape(spec)?;
        if block_shape.len() == 1 && tiling != Some(Tiling::SparseCore) {
            Some(vec![total * block_shape[0]])
        } else {
            let mut shape = Vec::with_capacity(block_shape.len() + 1);
            shape.push(total);
            shape.extend(block_shape);
            Some(shape)
        }
    };
    if prefetched_count > 0 && !is_trivial_windowing && prefetched_count > in_buffer_count {
        return Err(value_error(format!(
            "prefetched_count must be at most in_buffer_count for non-trivial windowing, got prefetched_count={prefetched_count} and in_buffer_count={in_buffer_count}"
        )));
    }
    Ok(BufferedRefPlan {
        aliases_source: false,
        in_buffer_count,
        out_buffer_count,
        grid_rank: if use_lookahead { grid_rank } else { None },
        window_shape: if prefetched_count > 0 {
            None
        } else {
            window_shape
        },
        needs_input_semaphores: buffer_type != BufferType::Output && !is_trivial_windowing,
        needs_output_semaphores: buffer_type != BufferType::Input && !is_trivial_windowing,
        tiling,
        is_trivial_windowing,
        prefetched_count,
    })
}

/// A source `BufferedRef`: pipeline slot metadata plus its cumulative slots.
#[derive(Clone, Debug)]
pub struct BufferedRef {
    /// The block spec.
    pub spec: BlockSpec,
    /// Buffer semantics.
    pub buffer_type: BufferType,
    /// Input slots.
    pub in_buffer_count: usize,
    /// Output slots.
    pub out_buffer_count: usize,
    /// Pipeline grid rank (lookahead buffers only).
    pub grid_rank: Option<usize>,
    /// Cumulative copy-in counter.
    pub copy_in_slot: Option<GridDim>,
    /// Cumulative wait-in counter.
    pub wait_in_slot: Option<GridDim>,
    /// Cumulative copy-out counter.
    pub copy_out_slot: Option<GridDim>,
    /// Cumulative wait-out counter.
    pub wait_out_slot: Option<GridDim>,
    /// Next grid indices to fetch for lookahead.
    pub next_fetch: Option<Vec<GridDim>>,
    /// The assumed tiling.
    pub tiling: Option<Tiling>,
    /// Whether the window covers the whole array.
    pub is_trivial_windowing: bool,
    /// Whether the buffer was allocated apart from the source.
    pub has_allocated_buffer: bool,
    /// Number of prefetched slots.
    pub prefetched_count: usize,
    /// Whether the folded pipeline awaits prefetched slots.
    pub await_prefetch: bool,
    /// Whether an external window ref has been bound (the source
    /// `window_ref is not None` check; the handle itself is opaque here).
    pub window_bound: bool,
}

impl BufferedRefBase for BufferedRef {
    fn spec(&self) -> &BlockSpec {
        &self.spec
    }

    fn buffer_type(&self) -> BufferType {
        self.buffer_type
    }

    fn in_buffer_count(&self) -> usize {
        self.in_buffer_count
    }

    fn out_buffer_count(&self) -> usize {
        self.out_buffer_count
    }

    fn is_buffered(&self) -> bool {
        self.in_buffer_count > 0 || self.out_buffer_count > 0
    }

    fn is_trivial_windowing(&self) -> bool {
        self.is_trivial_windowing
    }

    fn prefetched_count(&self) -> usize {
        self.prefetched_count
    }

    fn await_prefetch(&self) -> bool {
        self.await_prefetch
    }
}

impl BufferedRef {
    /// Builds a ref from a plan (allocation is the caller's responsibility).
    pub fn from_plan(plan: BufferedRefPlan, spec: BlockSpec, buffer_type: BufferType) -> Self {
        Self {
            spec,
            buffer_type,
            in_buffer_count: plan.in_buffer_count,
            out_buffer_count: plan.out_buffer_count,
            grid_rank: plan.grid_rank,
            copy_in_slot: None,
            wait_in_slot: None,
            copy_out_slot: None,
            wait_out_slot: None,
            next_fetch: None,
            tiling: plan.tiling,
            is_trivial_windowing: plan.is_trivial_windowing,
            has_allocated_buffer: !plan.aliases_source,
            prefetched_count: plan.prefetched_count,
            await_prefetch: false,
            window_bound: false,
        }
    }

    /// Source `use_lookahead`.
    pub fn use_lookahead(&self) -> bool {
        self.grid_rank.is_some()
    }

    /// Source `buffer_count`.
    pub fn buffer_count(&self) -> Result<usize, CoreIrError> {
        if !self.is_buffered() {
            return Err(value_error("buffer count is undefined"));
        }
        Ok(total_buffer_count(
            self.in_buffer_count,
            self.out_buffer_count,
            self.buffer_type,
        ))
    }

    /// Source `with_spec`.
    pub fn with_spec(mut self, spec: BlockSpec) -> Self {
        self.spec = spec;
        self
    }

    /// Source `with_next_fetch`.
    pub fn with_next_fetch(mut self, next_fetch: Option<Vec<GridDim>>) -> Self {
        self.next_fetch = next_fetch;
        self
    }

    /// Source `with_slot_index`: only provided slots are replaced.
    pub fn with_slot_index(
        mut self,
        copy_in_slot: Option<GridDim>,
        copy_out_slot: Option<GridDim>,
        wait_in_slot: Option<GridDim>,
        wait_out_slot: Option<GridDim>,
    ) -> Self {
        if let Some(slot) = copy_in_slot {
            self.copy_in_slot = Some(slot);
        }
        if let Some(slot) = copy_out_slot {
            self.copy_out_slot = Some(slot);
        }
        if let Some(slot) = wait_in_slot {
            self.wait_in_slot = Some(slot);
        }
        if let Some(slot) = wait_out_slot {
            self.wait_out_slot = Some(slot);
        }
        self
    }

    fn slot_modulo(&self, cumulative: Option<GridDim>) -> GridDim {
        match cumulative {
            Some(GridDim::Static(value)) => {
                GridDim::Static(value % self.buffer_count().expect("buffered ref"))
            }
            _ => GridDim::Dynamic,
        }
    }

    /// Source `current_copy_in_slot`.
    pub fn current_copy_in_slot(&self) -> GridDim {
        self.slot_modulo(self.copy_in_slot)
    }

    /// Source `current_copy_out_slot`.
    pub fn current_copy_out_slot(&self) -> GridDim {
        self.slot_modulo(self.copy_out_slot)
    }

    /// Source `current_wait_in_slot`.
    pub fn current_wait_in_slot(&self) -> GridDim {
        self.slot_modulo(self.wait_in_slot)
    }

    /// Source `current_wait_out_slot`.
    pub fn current_wait_out_slot(&self) -> GridDim {
        self.slot_modulo(self.wait_out_slot)
    }
}

impl BufferedRef {
    /// Source `next_fetch_indices`.
    pub fn next_fetch_indices(&self) -> Result<&[GridDim], CoreIrError> {
        if !self.use_lookahead() {
            return Err(value_error(
                "Can only get fetch indices if using lookahead.",
            ));
        }
        self.next_fetch
            .as_deref()
            .ok_or_else(|| value_error("next_fetch is None"))
    }

    /// Source `bind_existing_ref` (binding an external window ref).
    pub fn bind_existing_ref(mut self) -> Self {
        if !self.is_buffered() && !self.has_allocated_buffer {
            self.window_bound = true;
        }
        self
    }

    /// Source `unbind_refs`.
    pub fn unbind_refs(mut self) -> Self {
        if !self.is_buffered() && !self.has_allocated_buffer {
            self.window_bound = false;
        }
        self
    }

    /// Source `initialize_slots`: slots start at zero for each direction.
    pub fn initialize_slots(mut self) -> Result<Self, CoreIrError> {
        if !self.window_bound && self.prefetched_count > 0 {
            return Err(value_error(format!(
                "Expected external window buffer to be bound for prefetched input (prefetched_count={}), but window_ref is None. Ensure .with_window_ref(...) is called on the BufferedRef in allocations.",
                self.prefetched_count
            )));
        }
        let is_input = self.is_input();
        let is_output = self.is_output();
        self.copy_in_slot = is_input.then_some(GridDim::Static(0));
        self.wait_in_slot = is_input.then_some(GridDim::Static(0));
        self.copy_out_slot = is_output.then_some(GridDim::Static(0));
        self.wait_out_slot = is_output.then_some(GridDim::Static(0));
        self.next_fetch = self.grid_rank.map(|rank| vec![GridDim::Static(0); rank]);
        Ok(self)
    }

    fn advance_slot(slot: Option<GridDim>, predicate: Option<bool>) -> Option<GridDim> {
        let slot = slot?;
        match predicate {
            Some(true) => Some(increment(slot, 1)),
            Some(false) => Some(slot),
            None => Some(GridDim::Dynamic),
        }
    }

    /// Source `advance_copy_in_slot`.
    pub fn advance_copy_in_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_input() {
            return self;
        }
        self.copy_in_slot = Self::advance_slot(self.copy_in_slot, predicate);
        self
    }

    /// Source `advance_wait_in_slot`.
    pub fn advance_wait_in_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_input() {
            return self;
        }
        self.wait_in_slot = Self::advance_slot(self.wait_in_slot, predicate);
        self
    }

    /// Source `advance_copy_out_slot`.
    pub fn advance_copy_out_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_output() {
            return self;
        }
        self.copy_out_slot = Self::advance_slot(self.copy_out_slot, predicate);
        self
    }

    /// Source `advance_wait_out_slot`.
    pub fn advance_wait_out_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_output() {
            return self;
        }
        self.wait_out_slot = Self::advance_slot(self.wait_out_slot, predicate);
        self
    }

    /// Source `advance_next_fetch`.
    pub fn advance_next_fetch(mut self, grid: &[GridDim]) -> Result<Self, CoreIrError> {
        let Some(next_fetch) = self.next_fetch.take() else {
            return Err(value_error("next_fetch is None"));
        };
        self.next_fetch = Some(next_index(&next_fetch, grid, false));
        Ok(self)
    }

    /// Source `compute_slice`: needs the index map evaluation.
    pub fn compute_slice(&self) -> CoreIrError {
        crate::_src::core::CoreIrError::UnsupportedProvider {
            operation: "BufferedRef.compute_slice (index-map evaluation)",
        }
    }

    /// The DMA copies are effectful tracing operations.
    pub fn copy_boundary(operation: &'static str) -> CoreIrError {
        crate::_src::core::CoreIrError::UnsupportedProvider { operation }
    }
}

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------

/// Source `Scheduler`: sequences pipeline copies and waits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scheduler {
    /// Inner step number.
    pub step: GridDim,
    /// Offset-applied grid indices for the present step.
    pub indices: Vec<GridDim>,
    /// The pallas grid.
    pub grid: Vec<GridDim>,
    /// Grid index offsets (megacore).
    pub grid_offsets: Vec<GridDim>,
    /// Pipeline stage count.
    pub num_stages: usize,
    /// Whether blocks are traced under named scopes.
    pub trace_scopes: bool,
    /// Whether the pipeline uses explicit indices.
    pub explicit_indices: bool,
    /// Total number of linear steps.
    pub num_steps: GridDim,
    /// `step == 0`.
    pub first_step: Option<bool>,
    /// `step == num_steps - 1`.
    pub last_step: Option<bool>,
    /// Offset-applied indices for the next step.
    pub next_indices: Vec<GridDim>,
    /// Lookahead indices, indexed by lookahead distance.
    pub fetch_indices: Vec<Vec<GridDim>>,
    /// Lagging indices, indexed by lag distance.
    pub prev_indices: Vec<Vec<GridDim>>,
}

fn add_offset(indices: &[GridDim], offsets: &[GridDim]) -> Vec<GridDim> {
    indices
        .iter()
        .zip(offsets)
        .map(|(index, offset)| match (index, offset) {
            (GridDim::Static(index), GridDim::Static(offset)) => {
                GridDim::Static(index.wrapping_add(*offset))
            }
            _ => GridDim::Dynamic,
        })
        .collect()
}

fn product(grid: &[GridDim]) -> GridDim {
    grid.iter()
        .try_fold(1usize, |acc, dim| match dim {
            GridDim::Static(size) => Some(acc.wrapping_mul(*size)),
            GridDim::Dynamic => None,
        })
        .map_or(GridDim::Dynamic, GridDim::Static)
}

impl Scheduler {
    /// Source `Scheduler.__init__`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        step: GridDim,
        indices: &[GridDim],
        grid: &[GridDim],
        grid_offsets: &[GridDim],
        num_stages: usize,
        trace_scopes: bool,
        explicit_indices: bool,
    ) -> Self {
        let num_steps = product(grid);
        let first_step = match step {
            GridDim::Static(step) => Some(step == 0),
            GridDim::Dynamic => None,
        };
        let last_step = match (step, num_steps) {
            (GridDim::Static(step), GridDim::Static(num_steps)) => {
                Some(step as isize == num_steps as isize - 1)
            }
            _ => None,
        };
        let present = add_offset(indices, grid_offsets);
        let mut raw_next = next_index(indices, grid, false);
        let next = add_offset(&raw_next, grid_offsets);
        let mut fetch_indices = vec![present.clone(), next.clone()];
        let mut prev_indices = vec![present.clone()];
        let mut raw_prev = indices.to_vec();
        for _ in 0..num_stages.saturating_sub(1) {
            raw_prev = prev_index(&raw_prev, grid);
            raw_next = next_index(&raw_next, grid, false);
            prev_indices.push(add_offset(&raw_prev, grid_offsets));
            fetch_indices.push(add_offset(&raw_next, grid_offsets));
        }
        Self {
            step,
            indices: present,
            grid: grid.to_vec(),
            grid_offsets: grid_offsets.to_vec(),
            num_stages,
            trace_scopes,
            explicit_indices,
            num_steps,
            first_step,
            last_step,
            next_indices: next,
            fetch_indices,
            prev_indices,
        }
    }

    /// Source `out_of_fetch`: whether there are no more blocks to fetch.
    pub fn out_of_fetch(&self, buffered_ref: &dyn BufferedRefBase) -> Option<bool> {
        if !buffered_ref.is_buffered() {
            return Some(false);
        }
        match (self.step, self.num_steps) {
            (GridDim::Static(step), GridDim::Static(num_steps)) => Some(
                step as isize >= num_steps as isize - buffered_ref.in_buffer_count() as isize + 1,
            ),
            _ => None,
        }
    }

    fn index_map_boundary(operation: &'static str) -> CoreIrError {
        crate::_src::core::CoreIrError::UnsupportedProvider { operation }
    }

    /// Source `has_changed`: whether the block changed at `step - steps_back + 1`.
    pub fn has_changed(
        &self,
        buffered_ref: &dyn BufferedRefBase,
        steps_back: usize,
    ) -> Result<Option<bool>, CoreIrError> {
        if steps_back < 1 {
            return Err(value_error("steps_back must be at least 1"));
        }
        self.change_check(buffered_ref, "Scheduler.has_changed (index-map evaluation)")
    }

    fn change_check(
        &self,
        buffered_ref: &dyn BufferedRefBase,
        operation: &'static str,
    ) -> Result<Option<bool>, CoreIrError> {
        if !buffered_ref.is_buffered() || buffered_ref.is_trivial_windowing() {
            return Ok(Some(false));
        }
        if buffered_ref.has_indirect() {
            return Ok(Some(true));
        }
        Err(Self::index_map_boundary(operation))
    }

    /// Source `will_change_current`.
    pub fn will_change_current(
        &self,
        buffered_ref: &dyn BufferedRefBase,
    ) -> Result<Option<bool>, CoreIrError> {
        self.change_check(
            buffered_ref,
            "Scheduler.will_change_current (index-map evaluation)",
        )
    }

    /// Source `will_change_fetch`.
    pub fn will_change_fetch(
        &self,
        buffered_ref: &dyn BufferedRefBase,
    ) -> Result<Option<bool>, CoreIrError> {
        if buffered_ref.is_buffered()
            && !buffered_ref.is_trivial_windowing()
            && !buffered_ref.has_indirect()
            && buffered_ref.in_buffer_count() < 2
        {
            return self.has_changed(buffered_ref, 1);
        }
        self.change_check(
            buffered_ref,
            "Scheduler.will_change_fetch (index-map evaluation)",
        )
    }
}

// ---------------------------------------------------------------------------
// Pipeline allocation planning
// ---------------------------------------------------------------------------

/// Source `_zip_grid`: fills static grid dims from the dynamic grid spec.
pub fn zip_grid(dynamic_grid_spec: &[GridDim], static_grid_spec: &[GridDim]) -> Vec<GridDim> {
    let mut dynamic = dynamic_grid_spec.iter();
    static_grid_spec
        .iter()
        .map(|dim| match dim {
            GridDim::Dynamic => dynamic.next().copied().unwrap_or(GridDim::Dynamic),
            other => *other,
        })
        .collect()
}

/// Source `_jaxpr_has_primitive`, including nested subjaxprs.
pub fn jaxpr_has_primitive(jaxpr: &Jaxpr, primitive: &crate::_src::core::PrimitiveRef) -> bool {
    if jaxpr
        .eqns()
        .read()
        .expect("jaxpr eqns lock")
        .iter()
        .any(|eqn| eqn.primitive().same_identity(primitive))
    {
        return true;
    }
    crate::_src::core::subjaxprs(jaxpr)
        .any(|sub| sub.is_ok_and(|sub| jaxpr_has_primitive(&sub, primitive)))
}

/// Source `_spec_has_trivial_windowing`.
pub fn spec_has_trivial_windowing(
    spec: Option<&BlockSpec>,
    grid: &[GridDim],
    full_shape: &[usize],
) -> Result<bool, CoreIrError> {
    let Some(spec) = spec else {
        return Ok(true);
    };
    let Some(block_shape) = spec.block_shape.as_ref() else {
        return Ok(true);
    };
    for (block_dim, full_dim) in block_shape.iter().zip(full_shape) {
        if matches!(
            block_dim,
            BlockDim::BoundedSlice(_) | BlockDim::Indirect(_) | BlockDim::Squeezed
        ) {
            return Ok(false);
        }
        if block_dim.block_size() != *full_dim {
            return Ok(false);
        }
    }
    if spec.index_map.is_none() {
        return Ok(true);
    }
    let nontrivial = grid.iter().any(|dim| !matches!(dim, GridDim::Static(1)));
    if !nontrivial {
        return Ok(true);
    }
    Err(crate::_src::core::CoreIrError::UnsupportedProvider {
        operation: "spec_has_trivial_windowing (index-map tracing)",
    })
}

/// Source `PipelineStep`: context for one pipeline body invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineStep {
    /// Multi-dimensional grid indices for the current step.
    pub index: Vec<GridDim>,
    /// Linear iteration counter.
    pub local_index: GridDim,
}

/// One pipeline argument: its spec, value shape, and source memory space.
#[derive(Clone, Debug)]
pub struct PipelineRefSpec<'a> {
    /// The block spec (`None` for unwindowed arguments).
    pub spec: Option<BlockSpec>,
    /// Shape of the ref's value.
    pub value_shape: &'a [usize],
    /// Memory space of the source ref.
    pub memory_space: MemorySpaceValue,
}

/// Planned pipeline allocations, in source order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineAllocationPlans {
    /// Input buffer plans.
    pub inputs: Vec<BufferedRefPlan>,
    /// Output buffer plans.
    pub outputs: Vec<BufferedRefPlan>,
}

impl PipelineAllocationPlans {
    /// The flattened `(*in_brefs, *out_brefs)` order.
    pub fn into_vec(self) -> Vec<BufferedRefPlan> {
        let mut plans = self.inputs;
        plans.extend(self.outputs);
        plans
    }
}

fn pipeline_buffer_count(count: crate::_src::pallas::core::BufferCount) -> BufferCount {
    use crate::_src::pallas::core::BufferCount as Core;
    match count {
        Core::Single(count) => BufferCount::Int(count),
        Core::Pair(inputs, outputs) => BufferCount::Pair((inputs, outputs)),
    }
}

/// Source `_make_pipeline_allocations` without the ref allocations.
pub fn plan_pipeline_allocations(
    inputs: &[PipelineRefSpec<'_>],
    outputs: &[PipelineRefSpec<'_>],
    grid: Option<&[GridDim]>,
    tiling: Option<Tiling>,
) -> Result<PipelineAllocationPlans, CoreIrError> {
    let mut input_plans = Vec::with_capacity(inputs.len());
    for input in inputs {
        let Some(spec) = input.spec.as_ref() else {
            continue;
        };
        let mut buffer_count = BufferCount::Int(2);
        let mut use_lookahead = false;
        let mut prefetched_count = 0;
        let has_buffering = spec.pipeline_mode.is_some();
        if let Some(mode) = spec.pipeline_mode {
            buffer_count = pipeline_buffer_count(mode.buffer_count);
            use_lookahead = mode.use_lookahead;
            prefetched_count = mode.prefetched_count;
        }
        if use_lookahead && grid.is_none() {
            return Err(value_error("Grid must be specified when using lookahead."));
        }
        let grid_dims = grid.unwrap_or(&[]);
        let grid_rank = grid.map(<[GridDim]>::len);
        let is_trivial = spec_has_trivial_windowing(Some(spec), grid_dims, input.value_shape)?;
        if !has_buffering && is_trivial {
            buffer_count = BufferCount::Int(1);
        }
        input_plans.push(plan_buffered_ref(
            spec,
            input.value_shape,
            BufferType::Input,
            buffer_count,
            grid_rank,
            use_lookahead,
            &input.memory_space,
            tiling,
            is_trivial,
            prefetched_count,
        )?);
    }

    let mut output_plans = Vec::with_capacity(outputs.len());
    for output in outputs {
        let Some(spec) = output.spec.as_ref() else {
            continue;
        };
        let mut buffer_count = BufferCount::Int(2);
        let has_buffering = spec.pipeline_mode.is_some();
        if let Some(mode) = spec.pipeline_mode {
            buffer_count = pipeline_buffer_count(mode.buffer_count);
            if mode.use_lookahead {
                return Err(value_error("Output buffering does not support lookahead."));
            }
            if mode.revisit.is_some() {
                return Err(crate::_src::core::CoreIrError::Source(SourceError::new(
                    SourceErrorClass::NotImplementedError,
                    "emit_pipeline does not implement RevisitMode. A block may be revisited once the previous write back has landed: it is awaited out_buffer_count - 1 steps after the visit that wrote it, and an input_output block is re-fetched in_buffer_count - 1 steps before the revisit, so visits must be in_buffer_count + out_buffer_count - 1 grid steps apart.",
                )));
            }
        }
        let is_trivial =
            spec_has_trivial_windowing(Some(spec), grid.unwrap_or(&[]), output.value_shape)?;
        if !has_buffering && is_trivial {
            buffer_count = BufferCount::Int(1);
        }
        output_plans.push(plan_buffered_ref(
            spec,
            output.value_shape,
            BufferType::Output,
            buffer_count,
            None,
            false,
            &output.memory_space,
            tiling,
            is_trivial,
            0,
        )?);
    }
    Ok(PipelineAllocationPlans {
        inputs: input_plans,
        outputs: output_plans,
    })
}

/// Source `_rebind_grid_mapping_consts`: rebind index-map constants from the
/// flattened pipeline arguments.
pub fn rebind_grid_mapping_consts(
    grid_mapping: &crate::_src::pallas::core::GridMapping,
    all_index_map_consts: &[CoreIrValue],
) -> Result<crate::_src::pallas::core::GridMapping, CoreIrError> {
    let counts: Vec<usize> = grid_mapping
        .block_mappings
        .iter()
        .map(|mapping| {
            mapping
                .index_map_jaxpr
                .consts()
                .read()
                .expect("jaxpr consts lock")
                .len()
        })
        .collect();
    let consts_per_mapping = crate::_src::util::split_list_checked(all_index_map_consts, &counts)
        .map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })?;
    let mut updated = grid_mapping.clone();
    for (mapping, consts) in updated.block_mappings.iter_mut().zip(consts_per_mapping) {
        mapping.index_map_jaxpr = mapping
            .index_map_jaxpr
            .with_consts(consts)
            .map_err(|error| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::AssertionError,
                    format!("{error:?}"),
                ))
            })?;
    }
    Ok(updated)
}

/// Source `EmitPipelinePrimitiveArgs` flattened argument descriptor.
#[derive(Clone)]
pub struct EmitPipelinePrimitiveArgs {
    pub all_index_map_consts: Vec<CoreIrValue>,
    pub dynamic_grid_spec: Vec<CoreIrValue>,
    pub core_id: Option<CoreIrValue>,
    pub body_consts: Vec<CoreIrValue>,
    pub refs_flat: Vec<CoreIrValue>,
    pub allocations: Option<CoreIrValue>,
}

impl EmitPipelinePrimitiveArgs {
    /// Offset where body constants and refs begin.
    pub fn body_offset(&self) -> usize {
        self.all_index_map_consts.len()
            + self.dynamic_grid_spec.len()
            + usize::from(self.has_core_id())
    }

    /// Offset where flattened body refs begin.
    pub fn refs_offset(&self) -> usize {
        self.body_offset() + self.body_consts.len()
    }

    pub const fn has_core_id(&self) -> bool {
        self.core_id.is_some()
    }
}

/// Validates `emit_pipeline` arguments before tracing/lowering the body.
pub fn validate_emit_pipeline(
    grid: &[Option<usize>],
    has_core_axis: bool,
    has_core_axis_name: bool,
    dimension_semantics: Option<&[GridDimensionSemantics]>,
) -> Result<(), CoreIrError> {
    if let Some(size) = grid.iter().flatten().find(|&&size| size == 0) {
        return Err(value_error(format!(
            "All elements in the grid must be strictly positive, but got grid={grid:?} (zero at {size})"
        )));
    }
    if has_core_axis && has_core_axis_name {
        return Err(value_error(
            "Only one of `core_axis` or `core_axis_name` can be set.",
        ));
    }
    if let Some(semantics) = dimension_semantics
        && semantics.len() != grid.len()
    {
        return Err(value_error(format!(
            "Length of grid does not match length of dimension semantics. len(grid)={}, dimension_semantics.len()={}",
            grid.len(),
            semantics.len()
        )));
    }
    Ok(())
}

/// Native pipeline tracing/lowering remains a provider boundary.
pub fn emit_pipeline_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.mosaic.pipeline.emit_pipeline (native lowering)",
    }
}
