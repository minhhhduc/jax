//! Port of `jax/_src/pallas/helpers.py`.
//!
//! Scope: `empty_like` over an aval, `when`, `loop`, `select_ref` and the
//! tile-alignment helpers used by the backends.
//!
//! Provider boundaries kept explicit:
//! - `empty_ref_like` needs the `core.new_ref` allocation primitive, and
//!   `with_scoped`/`kernel` need the jaxpr tracing + `mpmd.mpmd_map` layers;
//!   those bases are not translated yet.
//! - `when` with an array condition lowers to `lax.cond`; without a tracing
//!   context the port reports that boundary, while the boolean form calls the
//!   body directly, matching the source.

use std::sync::Arc;

use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::state::types::{RefTarget, SelectTransform, TransformedRef};

pub use crate::_src::pallas::utils::{cdiv, next_power_of_2};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// The three source `pl.kernel` call modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelBodyMode {
    Decorator,
    Single,
    Multiple,
}

/// Validate the source `pl.kernel` body/mesh sequence contract before tracing.
pub fn validate_kernel_arguments(
    body: KernelBodyMode,
    mesh_is_sequence: bool,
    body_count: usize,
    mesh_count: usize,
) -> Result<(), CoreIrError> {
    match body {
        KernelBodyMode::Decorator if mesh_is_sequence => Err(value_error(
            "mesh cannot be a sequence when using pl.kernel as a decorator.",
        )),
        KernelBodyMode::Single if mesh_is_sequence => Err(value_error(
            "mesh cannot be a sequence when body is a single callable.",
        )),
        KernelBodyMode::Multiple if !mesh_is_sequence => Err(value_error(
            "mesh must be a sequence when body is a sequence of callables.",
        )),
        KernelBodyMode::Multiple if body_count != mesh_count => Err(value_error(
            "body and mesh sequences must have the same length.",
        )),
        _ => Ok(()),
    }
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

/// Whether `x` is a power of two (`x != 0`).
pub fn is_power_of_2(x: usize) -> bool {
    x != 0 && (x & (x - 1)) == 0
}

/// Round `x` up to a multiple of `alignment`.
pub fn align_up(x: usize, alignment: usize) -> Result<usize, CoreIrError> {
    let quotient = cdiv(x, alignment)?;
    quotient
        .checked_mul(alignment)
        .ok_or_else(|| overflow_error("aligned value exceeds usize"))
}

/// Round `x` down to a multiple of `alignment`.
pub fn align_down(x: usize, alignment: usize) -> Result<usize, CoreIrError> {
    if alignment == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ZeroDivisionError,
            "integer division or modulo by zero",
        )));
    }
    (x / alignment)
        .checked_mul(alignment)
        .ok_or_else(|| overflow_error("aligned value exceeds usize"))
}

/// Product of a shape.
pub fn prod_usize(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

// ---------------------------------------------------------------------------
// empty / empty_like
// ---------------------------------------------------------------------------

/// Source `empty` (`lax.empty`): an array of possibly uninitialized values.
pub fn empty(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::lax::lax::empty(shape, dtype)
}

/// Source `empty_like` for one leaf: the leaf's shape and dtype.
pub fn empty_like_aval(aval: &AbstractValueRef) -> Result<CoreIrValue, CoreIrError> {
    let comparison = aval.comparison().ok_or_else(|| {
        value_error("empty_like requires a value with shape and dtype")
    })?;
    let shape: Vec<usize> = comparison
        .shape
        .iter()
        .map(|dim| dim.to_string().parse::<usize>().unwrap_or(0))
        .collect();
    empty(&shape, comparison.dtype)
}

/// Source `empty_like` for a concrete leaf specification.
pub fn empty_like(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    empty(shape, dtype)
}

/// Source `empty_ref_like`.
///
/// Provider boundary: allocating a ref needs `core.new_ref`, which is not
/// translated, so the reference variant reports that boundary after the same
/// shape/dtype lookup.
pub fn empty_ref_like(aval: &AbstractValueRef) -> Result<CoreIrValue, CoreIrError> {
    let _ = empty_like_aval(aval)?;
    Err(not_implemented(
        "empty_ref_like needs core.new_ref, which is not translated",
    ))
}

// ---------------------------------------------------------------------------
// when / loop
// ---------------------------------------------------------------------------

/// Source `when` with a boolean condition: call the body when true.
pub fn when(condition: bool, body: impl FnOnce()) {
    if condition {
        body();
    }
}

/// Source `when` with an array condition.
///
/// Provider boundary: the array form lowers to `lax.cond`, which needs the
/// tracing context to turn the body and the no-op else branch into jaxprs.
pub fn when_array(condition: &CoreIrValue) -> Result<(), CoreIrError> {
    let _ = condition;
    Err(not_implemented(
        "pl.when with an array condition lowers to lax.cond and needs the tracing context",
    ))
}

fn trip_count(lower: isize, upper: isize, step: isize) -> Result<isize, CoreIrError> {
    if step == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ZeroDivisionError,
            "integer division or modulo by zero",
        )));
    }
    // Keep the subtraction and ceiling-division intermediates wider than the
    // public index type; Python's integers do not wrap at this boundary.
    let delta = upper as i128 - lower as i128;
    let divisor = step as i128;
    let numerator = delta + divisor - 1;
    let count = if (numerator < 0) != (divisor < 0) {
        -((-numerator).div_euclid(divisor))
    } else {
        numerator.div_euclid(divisor)
    };
    isize::try_from(count)
        .map_err(|_| overflow_error("pallas loop trip count does not fit in isize"))
}

/// Source `loop` without a carry: call `body(lower + idx * step)` for each
/// iteration.
pub fn loop_body(
    lower: isize,
    upper: isize,
    step: isize,
    mut body: impl FnMut(isize),
) -> Result<(), CoreIrError> {
    let count = trip_count(lower, upper, step)?;
    for index in 0..count {
        body(lower + index * step);
    }
    Ok(())
}

/// Source `loop` with a carry: `body(lower + idx * step, carry)` threads the
/// carry value.
pub fn loop_with_carry<T>(
    lower: isize,
    upper: isize,
    step: isize,
    init_carry: T,
    body: impl Fn(isize, T) -> T,
) -> Result<T, CoreIrError> {
    let count = trip_count(lower, upper, step)?;
    Ok(crate::_src::lax::control_flow::loops::fori_loop(
        0,
        count,
        |idx, carry| body(lower + idx * step, carry),
        init_carry,
    ))
}

// ---------------------------------------------------------------------------
// select_ref
// ---------------------------------------------------------------------------

/// Source `select_ref`: a `TransformedRef` selecting one of `refs` at `idx`.
pub fn select_ref(idx: &CoreIrValue, refs: Vec<CoreIrValue>) -> Result<TransformedRef, CoreIrError> {
    if refs.len() <= 1 {
        return Err(value_error(
            "At least two refs are required for pl.select_ref.",
        ));
    }
    let transform = Arc::new(SelectTransform { idx: idx.clone() });
    TransformedRef::new(RefTarget::Multi(refs), vec![transform]).map_err(CoreIrError::Source)
}

// ---------------------------------------------------------------------------
// kernel / with_scoped
// ---------------------------------------------------------------------------

/// Source `with_scoped`.
///
/// Provider boundary: the source traces the decorated function with allocated
/// refs and binds `run_scoped`; the tracing + allocation layers are not
/// translated, so this reports the boundary.
pub fn with_scoped() -> Result<(), CoreIrError> {
    Err(not_implemented(
        "pl.with_scoped needs the run_scoped tracing/allocation layer",
    ))
}

/// Source `kernel`: a convenience wrapper over `mpmd.mpmd_map`.
pub fn kernel() -> Result<(), CoreIrError> {
    Err(not_implemented(
        "pl.kernel needs mpmd.mpmd_map, which is not translated yet",
    ))
}
