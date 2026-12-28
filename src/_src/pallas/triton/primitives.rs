//! Source translation of `jax/_src/pallas/triton/primitives.py`
//! (`approx_tanh_asm`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

/// Frontend descriptor for `elementwise_inline_asm`; native lowering consumes
/// the assembly payload after this contract has been checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineAsmContract {
    pub asm: String,
    pub constraints: String,
    pub pack: usize,
    pub results: Vec<(Vec<usize>, DType)>,
}

/// Returns `(asm, constraint)` for PTX/ROCm `approx_tanh` matching `approx_tanh`.
pub fn approx_tanh_asm(dtype: DType) -> Result<(&'static str, &'static str), CoreIrError> {
    match dtype {
        DType::Float16 => Ok(("tanh.approx.f16 $0, $1;", "h")),
        DType::Bfloat16 => Ok(("tanh.approx.bf16 $0, $1;", "h")),
        DType::Float32 => Ok(("tanh.approx.f32 $0, $1;", "f")),
        DType::Float64 => Ok(("tanh.approx.f64 $0, $1;", "d")),
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "approx_tanh does not accept {} arrays",
                crate::_src::lax::utils::dtype_to_string(other)
            ),
        ))),
    }
}

/// Applies the source CUDA/ROCm restriction for the f64 approximate tanh path.
pub fn validate_approx_tanh_platform(dtype: DType, platform: &str) -> Result<(), CoreIrError> {
    if dtype == DType::Float64 && platform != "rocm" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "approx_tanh does not support float64 on CUDA; it is only supported on ROCm",
        )));
    }
    Ok(())
}

/// Source `AtomicOpType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicOpType {
    /// `xchg`.
    Xchg,
    /// `add`.
    Add,
    /// `max`.
    Max,
    /// `min`.
    Min,
    /// `and`.
    And,
    /// `or`.
    Or,
    /// `xor`.
    Xor,
}

impl AtomicOpType {
    /// The source enum value.
    pub const fn value(self) -> &'static str {
        match self {
            Self::Xchg => "xchg",
            Self::Add => "add",
            Self::Max => "max",
            Self::Min => "min",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
        }
    }
}

/// Source `_elementwise_inline_asm_abstract_eval`: all operands share a shape
/// and the declared result shapes/dtypes are returned.
pub fn elementwise_inline_asm_abstract_eval(
    arg_shapes: &[&[usize]],
    result_shapes: &[Vec<usize>],
    result_dtypes: &[DType],
) -> Result<Vec<(Vec<usize>, DType)>, CoreIrError> {
    if let Some(first) = arg_shapes.first() {
        if arg_shapes.iter().any(|shape| shape != first) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "All arguments of elementwise_inline_asm must have the same shape",
            )));
        }
    }
    if result_shapes.len() != result_dtypes.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "result_shape_dtypes must contain a shape and dtype for every result",
        )));
    }
    Ok(result_shapes
        .iter()
        .cloned()
        .zip(result_dtypes.iter().copied())
        .collect())
}

/// Builds the non-native portion of `elementwise_inline_asm_p.bind`.
pub fn build_elementwise_inline_asm_contract(
    asm: &str,
    constraints: &str,
    pack: usize,
    arg_shapes: &[&[usize]],
    result_shapes: &[Vec<usize>],
    result_dtypes: &[DType],
) -> Result<InlineAsmContract, CoreIrError> {
    let results = elementwise_inline_asm_abstract_eval(arg_shapes, result_shapes, result_dtypes)?;
    Ok(InlineAsmContract {
        asm: asm.to_owned(),
        constraints: constraints.to_owned(),
        pack,
        results,
    })
}

/// Source `atomic_rmw` value-dtype validation (the swap type check follows).
pub fn atomic_abstract_eval(
    ref_shape: &[usize],
    ref_dtype: DType,
    value_shape: &[usize],
    value_dtype: DType,
    atomic_type: AtomicOpType,
) -> Result<(), CoreIrError> {
    if ref_dtype == DType::Float16 && atomic_type != AtomicOpType::Add {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("`atomic_{}` does not support f16.", atomic_type.value()),
        )));
    }
    if matches!(
        ref_dtype,
        DType::Bool | DType::Int8 | DType::Int16 | DType::Bfloat16
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "`atomic_{}` does not support {}.",
                atomic_type.value(),
                crate::_src::lax::utils::dtype_to_string(ref_dtype)
            ),
        )));
    }
    if ref_shape != value_shape {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Invalid shape for `swap`. Ref shape: {ref_shape:?}. Value shape: {value_shape:?}."
            ),
        )));
    }
    if ref_dtype != value_dtype {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Invalid dtype for `swap`. Ref dtype: {}. Value dtype: {}.",
                crate::_src::lax::utils::dtype_to_string(ref_dtype),
                crate::_src::lax::utils::dtype_to_string(value_dtype)
            ),
        )));
    }
    Ok(())
}

/// Source `_atomic_cas_abstract_eval`: scalar ref/cmp/val with matching
/// cmp/val dtypes and shapes.
pub fn atomic_cas_abstract_eval(
    ref_shape: &[usize],
    cmp_shape: &[usize],
    cmp_dtype: DType,
    val_shape: &[usize],
    val_dtype: DType,
) -> Result<(Vec<usize>, DType), CoreIrError> {
    if cmp_dtype != val_dtype || cmp_shape != val_shape {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "cmp and val must have identical dtypes and shapes",
        )));
    }
    if !ref_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "ref must be scalar.",
        )));
    }
    if !cmp_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "cmp must be scalar.",
        )));
    }
    if !val_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "val must be scalar.",
        )));
    }
    Ok((val_shape.to_vec(), val_dtype))
}

/// Source `BarrierEffect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BarrierEffect;

impl crate::_src::effects::Effect for BarrierEffect {}

/// Source `barrier_effect`.
pub fn barrier_effect() -> crate::_src::effects::EffectValue {
    static BARRIER_EFFECT: std::sync::LazyLock<crate::_src::effects::EffectValue> =
        std::sync::LazyLock::new(|| crate::_src::effects::EffectValue::new(BarrierEffect));
    BARRIER_EFFECT.clone()
}

/// Source `max_contiguous`: a compiler hint; the eager value is the operand.
pub fn max_contiguous(
    operand: &crate::_src::core::CoreIrValue,
    values: &[usize],
) -> Result<crate::_src::core::CoreIrValue, CoreIrError> {
    let rank = crate::_src::lax::eval::value_as_ndarray_host(operand)
        .map_err(|error| error)?
        .shape()
        .len();
    validate_max_contiguous(rank, values)?;
    Ok(operand.clone())
}

/// Validates the compiler hint before it is passed to the native lowering.
pub fn validate_max_contiguous(rank: usize, values: &[usize]) -> Result<(), CoreIrError> {
    if rank != values.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            format!("max_contiguous expects one value per dimension: {values:?} for rank {rank}"),
        )));
    }
    Ok(())
}

/// Source `load`/`store` for Triton refs delegate to the Pallas primitives.
pub fn load_store_boundary(name: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!("pltpu.{name} needs the value-level ref-primitive layer"),
    ))
}
