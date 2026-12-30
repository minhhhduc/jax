//! Port of `jax/_src/pallas/hlo_interpreter.py`.
//!
//! Scope: the logical→interpret dtype/aval mapping, the dynamic slice/update
//! helpers, the grid-index carry, block-dimension padding and the
//! higher-order-primitive rule registry.
//!
//! Provider boundaries kept explicit:
//! - `kernel_to_hlo_jaxpr`/`eval_jaxpr_recursive`/`pallas_call_hlo_interpret`
//!   need the state-discharge jaxpr interpreter (`discharge_state`) which is
//!   not translated; `_initialize_output_vals` needs `BlockMapping`.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use crate::_src::core::{value_error, 
    AbstractValueRef, CoreIrError, CoreIrValue, Jaxpr, JaxprParams, Primitive, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::state::types::AbstractRef;

use super::core::{Semaphore, BarrierSemaphore};


fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, message))
}

/// A logical Pallas dtype: a builtin dtype or a semaphore extended dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalDType {
    /// A builtin dtype.
    Builtin(DType),
    /// The `semaphore` extended dtype.
    Semaphore,
    /// The `barrier_semaphore` extended dtype.
    BarrierSemaphore,
}

/// Source `_logical_to_interpret_mode_dtype`: semaphores interpret as `int16`.
pub fn logical_to_interpret_mode_dtype(dtype: LogicalDType) -> DType {
    match dtype {
        LogicalDType::Builtin(dtype) => dtype,
        LogicalDType::Semaphore | LogicalDType::BarrierSemaphore => {
            super::core::SEMAPHORE_INTERPRET_DTYPE
        }
    }
}

/// The source's `_rules.pallas_interpret_element_aval` dtype lookup.
pub fn semaphore_interpret_dtype<T: super::core::AbstractSemaphoreTyRules>() -> DType {
    let _ = T::pallas_interpret_element_aval();
    super::core::SEMAPHORE_INTERPRET_DTYPE
}

/// Initialize Pallas outputs, reusing aliased inputs and filling other outputs
/// with the source `uninitialized_value` sentinel.
pub fn initialize_output_values(
    input_args: &[CoreIrValue],
    output_avals: &[AbstractValueRef],
    input_output_aliases: &[(usize, usize)],
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let mut aliased_inputs = HashMap::new();
    for &(input, output) in input_output_aliases {
        if input >= input_args.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::IndexError,
                format!("input alias index {input} is out of bounds"),
            )));
        }
        if output >= output_avals.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::IndexError,
                format!("output alias index {output} is out of bounds"),
            )));
        }
        aliased_inputs.insert(output, input);
    }

    output_avals
        .iter()
        .enumerate()
        .map(|(index, aval)| {
            if let Some(&input) = aliased_inputs.get(&index) {
                return Ok(input_args[input].clone());
            }
            let comparison = aval.comparison().ok_or_else(|| {
                value_error("initialize_output_values requires shaped output avals")
            })?;
            let shape = comparison
                .shape
                .iter()
                .map(|dim| {
                    dim.to_string().parse::<usize>().map_err(|_| {
                        value_error(format!(
                            "initialize_output_values requires concrete output dimensions, got {dim}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            super::primitives::uninitialized_value(&shape, comparison.dtype)
        })
        .collect()
}

/// Source `_logical_aval_to_interpret_mode_aval`.
pub fn logical_aval_to_interpret_mode_aval(
    aval: &AbstractValueRef,
    dtype: LogicalDType,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some((inner, memory_space)) = aval.ref_parts() {
        let inner = logical_aval_to_interpret_mode_aval(&inner, dtype)?;
        let reference = AbstractRef::new(inner, memory_space, aval.ref_kind())
            .map_err(CoreIrError::Source)?;
        return Ok(AbstractValueRef::new(reference));
    }
    let comparison = aval.comparison().ok_or_else(|| {
        value_error("interpret mode conversion requires a shaped aval")
    })?;
    Ok(AbstractValueRef::new(ShapedArray::new(
        comparison.shape,
        logical_to_interpret_mode_dtype(dtype),
        comparison.weak_type,
    )))
}

/// Source `_dynamic_slice` (`jax/_src/pallas/hlo_interpreter.py:88-96`):
/// cast start indices to `int32`, bind `dynamic_slice_p`, then squeeze the
/// scalar index dimensions.
pub fn dynamic_slice(
    start_idx: &[CoreIrValue],
    block_shape: &[usize],
    value: &CoreIrValue,
    is_squeeze: &[bool],
) -> Result<CoreIrValue, CoreIrError> {
    let mut args = Vec::with_capacity(1 + start_idx.len());
    args.push(value.clone());
    for idx in start_idx {
        let idx = if crate::_src::numpy::lax_numpy::value_dtype(idx)? == DType::Int32 {
            idx.clone()
        } else {
            crate::_src::numpy::lax_numpy::astype(idx, DType::Int32)?
        };
        args.push(idx);
    }
    let params: JaxprParams = Arc::new(RwLock::new(
        [("slice_sizes".to_owned(), crate::_src::lax::lax::usizes(block_shape))]
            .into_iter()
            .collect(),
    ));
    let out = crate::_src::numpy::lax_numpy::apply(
        crate::_src::lax::lax::dynamic_slice_p(),
        &args,
        params,
    )?;
    let squeeze_dims: Vec<usize> = is_squeeze
        .iter()
        .enumerate()
        .filter_map(|(index, &squeeze)| if squeeze { Some(index) } else { None })
        .collect();
    if squeeze_dims.is_empty() {
        Ok(out)
    } else {
        crate::_src::lax::lax::squeeze(&out, &squeeze_dims)
    }
}

/// Source `_dynamic_update_slice` (`jax/_src/pallas/hlo_interpreter.py:99-105`):
/// cast start indices to `int32`, broadcast the update to the block shape (over
/// non-squeezed dims), then bind `dynamic_update_slice_p`.
pub fn dynamic_update_slice(
    start_idx: &[CoreIrValue],
    block_shape: &[usize],
    value: &CoreIrValue,
    update: &CoreIrValue,
    is_squeeze: &[bool],
) -> Result<CoreIrValue, CoreIrError> {
    let mut cast_idx = Vec::with_capacity(start_idx.len());
    for idx in start_idx {
        let idx = if crate::_src::numpy::lax_numpy::value_dtype(idx)? == DType::Int32 {
            idx.clone()
        } else {
            crate::_src::numpy::lax_numpy::astype(idx, DType::Int32)?
        };
        cast_idx.push(idx);
    }
    let broadcast_dims: Vec<usize> = is_squeeze
        .iter()
        .enumerate()
        .filter_map(|(index, &squeeze)| if !squeeze { Some(index) } else { None })
        .collect();
    let update = crate::_src::lax::lax::broadcast_in_dim(update, block_shape, &broadcast_dims)?;
    let mut args = Vec::with_capacity(2 + cast_idx.len());
    args.push(value.clone());
    args.push(update);
    args.extend(cast_idx);
    crate::_src::numpy::lax_numpy::apply(
        crate::_src::lax::lax::dynamic_update_slice_p(),
        &args,
        JaxprParams::default(),
    )
}

/// Source `_get_next_indices`: increment the grid index with carry, wrapping to
/// zero at each dimension boundary.
pub fn get_next_indices(grid: &[usize], indices: &[usize]) -> Vec<usize> {
    let mut next = vec![0usize; indices.len()];
    let mut carry = true;
    for position in (0..indices.len()).rev() {
        let index = indices[position];
        let incremented = if carry { index + 1 } else { index };
        carry = grid[position] == incremented;
        next[position] = if carry { 0 } else { incremented };
    }
    next
}

/// Source `_pad_to_block_dimension`: pad every dimension up to a multiple of
/// its block size with uninitialized values.
pub fn pad_to_block_dimension(
    value: &CoreIrValue,
    block_shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(value)?;
    if shape.len() != block_shape.len() {
        return Err(value_error(
            "value rank must match the block shape rank",
        ));
    }
    let padded_shape: Vec<usize> = shape
        .iter()
        .zip(block_shape.iter())
        .map(|(&dim, &block)| {
            if block == 0 {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ZeroDivisionError,
                    "integer division or modulo by zero",
                )));
            }
            dim.div_ceil(block)
                .checked_mul(block)
                .ok_or_else(|| overflow_error("padded block dimension exceeds usize"))
        })
        .collect::<Result<_, _>>()?;
    if padded_shape == shape {
        return Ok(value.clone());
    }
    let padding_config: Vec<(isize, isize, isize)> = padded_shape
        .iter()
        .zip(shape.iter())
        .map(|(&padded, &dim)| (0, (padded - dim) as isize, 0))
        .collect();
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(value)?;
    let pad_value = super::primitives::uninitialized_value(&[], dtype)?;
    crate::_src::lax::lax::pad(value, &pad_value, &padding_config)
}

// ---------------------------------------------------------------------------
// Higher-order primitive rules
// ---------------------------------------------------------------------------

/// Recurse into a sub-jaxpr of a higher-order primitive.
pub trait HopRecurse {
    /// Recurse into `jaxpr` with `args`.
    fn recurse(
        &self,
        jaxpr: &Jaxpr,
        args: &[CoreIrValue],
    ) -> Result<Vec<CoreIrValue>, CoreIrError>;
}

/// A rule for a higher-order primitive (`make_hop_rule`).
pub type HopRule = Arc<
    dyn Fn(&dyn HopRecurse, &[CoreIrValue], &JaxprParams) -> Result<Vec<CoreIrValue>, CoreIrError>
        + Send
        + Sync,
>;

static HOP_RULES: LazyLock<RwLock<HashMap<usize, HopRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Source `make_hop_rule`: register one rule for `primitive`.
pub fn make_hop_rule(primitive: &Primitive, rule: HopRule) {
    HOP_RULES
        .write()
        .expect("hop-rules lock poisoned")
        .insert(primitive.allocation_id(), rule);
}

/// Look up the rule registered for `primitive`.
pub fn get_hop_rule(primitive: &PrimitiveRef) -> Option<HopRule> {
    HOP_RULES
        .read()
        .expect("hop-rules lock poisoned")
        .get(&primitive.allocation_id())
        .cloned()
}

// ---------------------------------------------------------------------------
// Boundaries
// ---------------------------------------------------------------------------

/// Source `_initialize_output_vals`.
pub fn initialize_output_vals() -> Result<(), CoreIrError> {
    Err(not_implemented(
        "hlo_interpreter._initialize_output_vals needs BlockMapping, which is not translated",
    ))
}

/// Source `kernel_to_hlo_jaxpr`.
pub fn kernel_to_hlo_jaxpr() -> Result<(), CoreIrError> {
    Err(not_implemented(
        "kernel_to_hlo_jaxpr needs state_discharge.discharge_state, which is not translated",
    ))
}

/// Source `eval_jaxpr_recursive`.
pub fn eval_jaxpr_recursive() -> Result<(), CoreIrError> {
    Err(not_implemented(
        "eval_jaxpr_recursive needs the discharge-capable jaxpr interpreter",
    ))
}

/// Source `pallas_call_hlo_interpret`.
pub fn pallas_call_hlo_interpret() -> Result<(), CoreIrError> {
    Err(not_implemented(
        "pallas_call_hlo_interpret needs kernel_to_hlo_jaxpr and the jaxpr interpreter",
    ))
}

/// Keep the semaphore dtype helpers linked for callers that only need names.
pub fn semaphore_interpret_dtypes() -> (DType, DType) {
    (
        semaphore_interpret_dtype::<Semaphore>(),
        semaphore_interpret_dtype::<BarrierSemaphore>(),
    )
}
