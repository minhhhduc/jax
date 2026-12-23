//! Source translation of `jax/_src/pallas/mosaic_gpu/primitives.py`
//! (`WARP_SIZE`, `WARPGROUP_SIZE`, and `check_ref_is_abstract_ref`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const WARP_SIZE: usize = 32;
pub const WARPGROUP_SIZE: usize = 128;

/// Matches `_check_ref` reference-type validation.
pub fn check_ref_is_abstract_ref(
    is_ref: bool,
    name: &str,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    if !is_ref {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("{name} must be a reference, got {aval_repr}"),
        )));
    }
    Ok(())
}

use crate::_src::layout::LayoutMode;
use crate::_src::pallas::core::MemorySpace as PallasMemorySpace;
use crate::_src::pallas::mosaic_gpu::core::MemorySpace;

fn type_error(message: impl Into<String>) -> CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::TypeError,
        message,
    ))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::ValueError,
        message,
    ))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::OverflowError,
        message,
    ))
}

fn zero_division_error(message: impl Into<String>) -> CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::ZeroDivisionError,
        message,
    ))
}

fn gpu_space_name(space: MemorySpace) -> &'static str {
    match space {
        MemorySpace::Gmem => "GMEM",
        MemorySpace::Smem => "SMEM",
        MemorySpace::Tmem => "TMEM",
        MemorySpace::Regs => "REGS",
    }
}

/// Source `_check_ref`: validates a ref's memory space.
///
/// `memory_space` is the ref's GPU memory space; `None` stands for the
/// source's missing/`DEFAULT` space, which is treated as GMEM.
pub fn check_ref(
    memory_space: Option<MemorySpace>,
    expected: MemorySpace,
    name: &str,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    let effective = memory_space.unwrap_or(MemorySpace::Gmem);
    if effective != expected {
        return Err(value_error(format!(
            "{name} must be a {} reference, got {aval_repr}",
            gpu_space_name(expected)
        )));
    }
    Ok(())
}

/// Source `_check_ref` for the SMEM barrier operands.
pub fn check_barrier_ref(
    memory_space: Option<MemorySpace>,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    check_ref(memory_space, MemorySpace::Smem, "barrier", aval_repr)
}

/// Source `_check_ref`'s non-ref branch.
pub fn check_is_ref(is_ref: bool, name: &str, aval_repr: &str) -> Result<(), CoreIrError> {
    if !is_ref {
        return Err(type_error(format!(
            "{name} must be a reference, got {aval_repr}"
        )));
    }
    Ok(())
}

/// Source `_check_layout_mode`.
pub fn check_layout_mode(layout_mode: LayoutMode) -> Result<(), CoreIrError> {
    if !matches!(layout_mode, LayoutMode::PallasGpu | LayoutMode::Auto) {
        let name = match layout_mode {
            LayoutMode::Auto => "LayoutMode.AUTO",
            LayoutMode::Jax => "LayoutMode.JAX",
            LayoutMode::PallasTpu => "LayoutMode.PALLAS_TPU",
            LayoutMode::PallasGpu => "LayoutMode.PALLAS_GPU",
        };
        return Err(value_error(format!(
            "Layout mode must be PALLAS_GPU or AUTO, when tracing a Pallas/Mosaic GPU kernel, but got {name}"
        )));
    }
    Ok(())
}

/// Source `_wait_gmem_to_smem_abstract_eval` argument check.
pub fn wait_gmem_to_smem_checks(n: i64) -> Result<(), CoreIrError> {
    if n < 0 {
        return Err(value_error(format!(
            "n must be a non-negative integer, got {n}"
        )));
    }
    Ok(())
}

/// Source `_wait_smem_to_gmem_abstract_eval` argument check.
pub fn wait_smem_to_gmem_checks(n: i64) -> Result<(), CoreIrError> {
    if n < 0 {
        return Err(value_error(format!(
            "n must be a non-negative integer, got {n}"
        )));
    }
    Ok(())
}

/// Source `wgmma_wait_effectful_abstract_eval` argument check.
pub fn wgmma_wait_checks(n: i64) -> Result<(), CoreIrError> {
    if n < 0 {
        return Err(value_error(format!(
            "n must be a non-negative integer, got {n}"
        )));
    }
    Ok(())
}

/// Source `_set_max_registers_abstract_eval` argument checks.
pub fn set_max_registers_checks(n: i64, action: &str) -> Result<(), CoreIrError> {
    if n <= 0 || n % 8 != 0 {
        return Err(value_error(format!(
            "n must be a positive multiple of 8, got {n}"
        )));
    }
    if action != "increase" && action != "decrease" {
        return Err(value_error(format!(
            "action must be 'increase' or 'decrease', got '{action}'"
        )));
    }
    Ok(())
}

/// Source `_check_ref` accepting the pallas default memory space.
pub fn check_ref_from_pallas(
    memory_space: Option<PallasMemorySpace>,
    expected: MemorySpace,
    name: &str,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    match memory_space {
        None | Some(PallasMemorySpace::Default) => {
            check_ref(Some(MemorySpace::Gmem), expected, name, aval_repr)
        }
        Some(_) => Err(value_error(format!(
            "{name} must be a {} reference, got {aval_repr}",
            gpu_space_name(expected)
        ))),
    }
}

/// One operand of a GPU copy primitive, reduced to its abstract facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyOperand {
    /// The operand's GPU memory space (`None` means missing/`DEFAULT`).
    pub memory_space: Option<MemorySpace>,
    /// The operand dtype.
    pub dtype: crate::_src::dtypes::DType,
    /// The operand shape.
    pub shape: Vec<usize>,
    /// A representation used in diagnostics.
    pub aval_repr: String,
}

/// Source `_IM2COL_INDEXING_ERROR`.
pub const IM2COL_INDEXING_ERROR: &str = "im2col_ref must be indexed with a unit-stride row slice, scalar filter offsets for each window dimension, and a unit-stride channel slice.";

fn py_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_owned(),
        [only] => format!("({only},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn check_copy_dtypes_and_shapes(src: &CopyOperand, dst: &CopyOperand) -> Result<(), CoreIrError> {
    if src.dtype != dst.dtype {
        return Err(value_error(format!(
            "Expected dtypes to match but src had type {} and dst had type {}",
            src.dtype, dst.dtype
        )));
    }
    if src.shape != dst.shape {
        return Err(value_error(format!(
            "Expected shapes to match, but src has shape {} and dst has shape {}",
            py_shape(&src.shape),
            py_shape(&dst.shape)
        )));
    }
    Ok(())
}

/// Source `_copy_smem_to_gmem_abstract_eval` checks.
pub fn copy_smem_to_gmem_checks(src: &CopyOperand, dst: &CopyOperand) -> Result<(), CoreIrError> {
    check_ref(src.memory_space, MemorySpace::Smem, "src", &src.aval_repr)?;
    check_ref(dst.memory_space, MemorySpace::Gmem, "dst", &dst.aval_repr)?;
    check_copy_dtypes_and_shapes(src, dst)
}

/// Options of the gmem-to-smem copy abstract evaluation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GmemToSmemOptions {
    /// The optional barrier operand.
    pub barrier: Option<CopyOperand>,
    /// Whether the first source transform is an im2col transform.
    pub first_transform_is_im2col: bool,
    /// Names of the transforms following the im2col transform that are not
    /// indexers (the source rejects those).
    pub non_indexer_names: Vec<String>,
    /// The source ref rank after transforms.
    pub src_ndim: usize,
    /// The partitioned dimension for leader-tracked copies.
    pub partition_axis: Option<usize>,
    /// Product of the collective axis sizes.
    pub axis_size: usize,
}

/// Source `_copy_gmem_to_smem_abstract_eval` checks.
pub fn copy_gmem_to_smem_checks(
    src: &CopyOperand,
    dst: &CopyOperand,
    options: &GmemToSmemOptions,
) -> Result<(), CoreIrError> {
    check_ref(src.memory_space, MemorySpace::Gmem, "src", &src.aval_repr)?;
    check_ref(dst.memory_space, MemorySpace::Smem, "dst", &dst.aval_repr)?;
    if let Some(barrier) = &options.barrier {
        check_ref(
            barrier.memory_space,
            MemorySpace::Smem,
            "barrier",
            &barrier.aval_repr,
        )?;
    }
    if options.first_transform_is_im2col {
        if !options.non_indexer_names.is_empty() {
            return Err(CoreIrError::Source(crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::NotImplementedError,
                format!(
                    "Only indexing is supported on im2col-transformed refs, got [{}]",
                    options.non_indexer_names.join(", ")
                ),
            )));
        }
        if options.src_ndim != 2 {
            return Err(value_error(IM2COL_INDEXING_ERROR));
        }
    }
    if src.dtype != dst.dtype {
        return Err(value_error(format!(
            "Expected dtypes to match but src had type {} and dst had type {}",
            src.dtype, dst.dtype
        )));
    }
    let axis_size = options.axis_size;
    let expected_src_shape: Vec<usize> = dst
        .shape
        .iter()
        .enumerate()
        .map(|(index, &dim)| {
            if Some(index) == options.partition_axis {
                dim.checked_mul(axis_size)
            } else {
                Some(dim)
            }
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| overflow_error("copy source shape overflows usize"))?;
    if src.shape != expected_src_shape {
        let partitioned_desc = match options.partition_axis {
            Some(axis) => format!("Dim {axis} is partitioned over an axis of size {axis_size}."),
            None => String::new(),
        };
        return Err(value_error(format!(
            "Expected source shape to be {}, but got {}. {partitioned_desc}",
            py_shape(&expected_src_shape),
            py_shape(&src.shape)
        )));
    }
    Ok(())
}

/// Effects of the copy primitives: read the source ref, write the destination.
pub fn copy_effects() -> crate::_src::effects::Effects {
    use crate::_src::state::types::{ReadEffect, WriteEffect};
    let mut effects = crate::_src::effects::Effects::new();
    effects.insert(ReadEffect::new(0));
    effects.insert(WriteEffect::new(1));
    effects
}

/// Source `_barrier_arrive_abstract_eval` checks.
pub fn barrier_arrive_checks(
    memory_space: Option<MemorySpace>,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    check_barrier_ref(memory_space, aval_repr)
}

/// Source barrier arrive/arrive-and-wait effects.
pub fn barrier_effects() -> crate::_src::effects::Effects {
    let mut effects = crate::_src::effects::Effects::new();
    effects.insert(crate::_src::pallas::mosaic_gpu::core::memory_effect());
    effects
}

/// Source `_barrier_test_abstract_eval` output aval (a scalar bool).
pub fn barrier_test_abstract_value() -> crate::_src::core::AbstractValueRef {
    crate::_src::core::AbstractValueRef::new(crate::_src::core::ShapedArray::new(
        Vec::new(),
        crate::_src::dtypes::DType::Bool,
        false,
    ))
}

/// Source `_print_layout_abstract_eval` effects.
pub fn print_layout_effects() -> crate::_src::effects::Effects {
    let mut effects = crate::_src::effects::Effects::new();
    effects.insert(crate::_src::debugging::debug_effect());
    effects
}

/// Source `_extract_im2col_copy_params` result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Im2ColCopyParams {
    /// Window start bounds from the transform.
    pub window_start_bounds: Vec<(isize, isize)>,
    /// `(n, *window_starts, col_base)` start indices.
    pub start_indices: Vec<isize>,
    /// Filter offsets selected by the indexers.
    pub filter_offsets: Vec<isize>,
}

/// Source `_extract_im2col_copy_params` arithmetic.
///
/// `indexers_valid` is the caller's merged-indexer check (one unit-stride row
/// slice, scalar filter offsets, one unit-stride channel slice).
pub fn extract_im2col_copy_params(
    gmem_shape: &[usize],
    transform: &crate::_src::pallas::mosaic_gpu::core::Im2ColTransform,
    row_base: isize,
    col_base: isize,
    filter_offsets: &[isize],
    indexers_valid: bool,
) -> Result<Im2ColCopyParams, CoreIrError> {
    if !indexers_valid {
        return Err(value_error(IM2COL_INDEXING_ERROR));
    }
    let spatial_out = transform.spatial_out_shape(gmem_shape)?;
    let window_start_bounds = transform.window_start_bounds();
    let mut flat_idx = row_base;
    let mut window_starts = Vec::with_capacity(spatial_out.len());
    for (&s_out, &(lo, _)) in spatial_out
        .iter()
        .rev()
        .zip(window_start_bounds.iter().rev())
    {
        if s_out < 1 {
            return Err(value_error(format!(
                "im2col_ref spatial output size must be positive, got {s_out}"
            )));
        }
        let start = flat_idx.rem_euclid(s_out) + lo;
        window_starts.push(start);
        flat_idx = flat_idx.div_euclid(s_out);
    }
    window_starts.reverse();
    let mut start_indices = Vec::with_capacity(window_starts.len() + 2);
    start_indices.push(flat_idx);
    start_indices.extend(window_starts);
    start_indices.push(col_base);
    Ok(Im2ColCopyParams {
        window_start_bounds,
        start_indices,
        filter_offsets: filter_offsets.to_vec(),
    })
}

/// One GMEM-ref transform kind in [`extract_gmem_copy_params`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GmemTransformKind {
    /// A peer-memory transform.
    Peer,
    /// A multicast transform with its collective axes.
    Multicast { collective_axes: Vec<String> },
    /// An indexer.
    Indexer,
    /// Any other transform (its name).
    Other(String),
}

/// Source `_extract_gmem_copy_params` validation.
pub fn extract_gmem_copy_params(
    kinds: &[GmemTransformKind],
    supports_multicast: bool,
    mesh_axis_names: Option<&[String]>,
) -> Result<(), CoreIrError> {
    for kind in kinds {
        match kind {
            GmemTransformKind::Peer | GmemTransformKind::Indexer => {}
            GmemTransformKind::Multicast { collective_axes } => {
                if !supports_multicast {
                    return Err(value_error(
                        "Multicast refs are not supported by this primitive.",
                    ));
                }
                let Some(mesh_axis_names) = mesh_axis_names else {
                    return Err(value_error(
                        "JAX device mesh is required by multicast copies, but not defined. Use jax.set_mesh.",
                    ));
                };
                let mut requested: Vec<&String> = collective_axes.iter().collect();
                requested.sort();
                requested.dedup();
                let mut mesh: Vec<&String> = mesh_axis_names.iter().collect();
                mesh.sort();
                mesh.dedup();
                if requested != mesh {
                    return Err(CoreIrError::Source(crate::_src::core::SourceError::new(
                        crate::_src::core::SourceErrorClass::NotImplementedError,
                        format!(
                            "Only collective_axes that include all JAX device mesh  axes are supported, but got {collective_axes:?}. Make sure to pass collective_axes={mesh_axis_names:?}"
                        ),
                    )));
                }
            }
            GmemTransformKind::Other(_) => {
                return Err(CoreIrError::Source(crate::_src::core::SourceError::new(
                    crate::_src::core::SourceErrorClass::NotImplementedError,
                    "Non-indexing transforms on GMEM refs are not implemented.",
                )));
            }
        }
    }
    Ok(())
}

/// Source `_extract_smem_copy_params`: split off a leading unswizzle and undo
/// the remaining transforms.
///
/// The source then converts each undone transform with `to_gpu_transform`;
/// that MGpu conversion is a provider boundary here.
pub fn extract_smem_copy_params(
    aval: &crate::_src::core::AbstractValueRef,
    transforms: &[std::sync::Arc<dyn crate::_src::state::types::Transform>],
) -> Result<
    (
        Option<usize>,
        Vec<Box<dyn crate::_src::state::types::Transform>>,
    ),
    CoreIrError,
> {
    if transforms.is_empty() {
        return Ok((None, Vec::new()));
    }
    let (swizzle, remaining) = match transforms[0].swizzle_width() {
        Some(swizzle) => (Some(swizzle), &transforms[1..]),
        None => (None, transforms),
    };
    let reversed = crate::_src::pallas::core::undo_transforms(aval, remaining)?;
    Ok((swizzle, reversed))
}

/// One barrier index: an integer or a slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BarrierIndex {
    /// An integer index.
    Int(isize),
    /// A slice with an optional start and optional stride.
    Slice {
        /// The slice start (or `None`).
        start: Option<isize>,
        /// The slice stride (or `None` for the source default of 1).
        stride: Option<isize>,
    },
}

/// One transform accepted by [`barrier_base_index`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BarrierTransform {
    /// An indexer with its indices.
    Indexer(Vec<BarrierIndex>),
    /// Any other transform.
    Other(String),
}

/// Source `_get_barrier_base_index` arithmetic for static indices.
pub fn barrier_base_index(
    shape: &[usize],
    transforms: &[BarrierTransform],
) -> Result<Option<isize>, CoreIrError> {
    if transforms.is_empty() {
        return Ok(None);
    }
    let mut size = 1usize;
    for &dimension in shape {
        size = size
            .checked_mul(dimension)
            .ok_or_else(|| overflow_error("barrier reference shape overflows usize"))?;
    }
    let mut strides = Vec::with_capacity(shape.len());
    for &dimension in shape {
        if dimension == 0 {
            return Err(zero_division_error("integer division or modulo by zero"));
        }
        size /= dimension;
        strides.push(
            isize::try_from(size)
                .map_err(|_| overflow_error("barrier reference stride overflows isize"))?,
        );
    }
    let mut base_index: Option<isize> = None;
    for transform in transforms {
        let BarrierTransform::Indexer(indices) = transform else {
            return Err(value_error("Barrier does not support arbitrary transforms"));
        };
        let snapshot = strides.clone();
        let mut num_int_idxs = 0usize;
        for (position, (index, stride)) in indices.iter().zip(&snapshot).enumerate() {
            let value = match index {
                BarrierIndex::Slice { start, stride } => {
                    if let Some(stride) = stride
                        && *stride != 1
                    {
                        return Err(CoreIrError::Source(crate::_src::core::SourceError::new(
                            crate::_src::core::SourceErrorClass::NotImplementedError,
                            "Barrier does not support slice with `stride != 1`",
                        )));
                    }
                    match start {
                        Some(start) => *start,
                        None => {
                            return Err(value_error(format!(
                                "Barrier can only be indexed with integers or slices, got None"
                            )));
                        }
                    }
                }
                BarrierIndex::Int(value) => {
                    strides.remove(position - num_int_idxs);
                    num_int_idxs += 1;
                    *value
                }
            };
            let contribution = value
                .checked_mul(*stride)
                .ok_or_else(|| overflow_error("barrier base index overflows isize"))?;
            base_index = Some(match base_index {
                Some(current) => current
                    .checked_add(contribution)
                    .ok_or_else(|| overflow_error("barrier base index overflows isize"))?,
                None => contribution,
            });
        }
    }
    Ok(base_index)
}

/// One GMEM slice part for [`split_gmem_slice`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GmemSlicePart {
    /// A static `slice(start, stop)`.
    StaticSlice {
        /// The slice start.
        start: isize,
        /// The slice stop.
        stop: isize,
    },
    /// A value only known at lowering time.
    Ir(String),
}

/// Source `_split_gmem_slice` for static slices; IR values are a boundary.
pub fn split_gmem_slice(parts: &[GmemSlicePart]) -> Result<(Vec<isize>, Vec<isize>), CoreIrError> {
    let mut indices = Vec::with_capacity(parts.len());
    let mut lengths = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            GmemSlicePart::StaticSlice { start, stop } => {
                indices.push(*start);
                lengths.push(
                    stop.checked_sub(*start)
                        .ok_or_else(|| overflow_error("GMEM slice length overflows isize"))?,
                );
            }
            GmemSlicePart::Ir(_name) => {
                return Err(CoreIrError::UnsupportedProvider {
                    operation: "mosaic_gpu._split_gmem_slice (IR values)",
                });
            }
        }
    }
    Ok((indices, lengths))
}
