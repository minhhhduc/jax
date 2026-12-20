//! Source translation of `jax/_src/pallas/mosaic_gpu/primitives.py`
//! (`WARP_SIZE`, `WARPGROUP_SIZE`, and `check_ref_is_abstract_ref`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const WARP_SIZE: usize = 32;
pub const WARPGROUP_SIZE: usize = 128;

/// Matches `_check_ref` reference-type validation.
pub fn check_ref_is_abstract_ref(is_ref: bool, name: &str, aval_repr: &str) -> Result<(), CoreIrError> {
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

fn check_copy_dtypes_and_shapes(
    src: &CopyOperand,
    dst: &CopyOperand,
) -> Result<(), CoreIrError> {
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
pub fn copy_smem_to_gmem_checks(
    src: &CopyOperand,
    dst: &CopyOperand,
) -> Result<(), CoreIrError> {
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
                dim * axis_size
            } else {
                dim
            }
        })
        .collect();
    if src.shape != expected_src_shape {
        let partitioned_desc = match options.partition_axis {
            Some(axis) => format!(
                "Dim {axis} is partitioned over an axis of size {axis_size}."
            ),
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
