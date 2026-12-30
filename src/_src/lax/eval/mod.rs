//! Host-array execution provider for the translated `lax` primitives.
//!
//! Port-specific seam (no upstream counterpart): `JaxprEvalProvider` binds the
//! lax primitives translated in [`super::lax`] to the host-array substrate so
//! jaxprs can be evaluated end-to-end without a native backend. This is the
//! reference execution path, not a replacement for PJRT/XLA lowering; the
//! primitives without host implementations (reduce/reduce_window/conv/gather/
//! scatter and the control-flow calls) report an explicit provider error.

use crate::_src::core::{type_error};
use std::any::Any;
use std::sync::Arc;

use num_bigint::BigInt;

use crate::_src::array::Array;
use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, JaxprConstructionRuntime, JaxprEqn,
    JaxprEqnContext, JaxprEqnContextProvider, JaxprEvalProvider, JaxprParams, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass, TraceRef,
};
use super::super::dtypes::DType;
use super::super::ndarray_host::{BinOp, NdArrayValue, NdArrayScalar, UnOp};
use super::super::interpreters::partial_eval::{
    DynamicJaxprTrace, DynamicJaxprTracer, DynamicJaxprValue, DynamicPrimitiveEvalOutput,
    PartialEvalRuntime, PartialEvalValueProvider, dynamic_default_process_primitive,
};
use super::super::lax_reference as reference;
use super::super::source_info_util::{NameStack, SourceInfo};
use super::lax::{
    param_dimension_numbers, param_dtype, param_int, param_ints, param_padding_config,
};


use crate::_src::ndarray_host::host_error;

fn invalid_parameter(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn to_usize(value: &BigInt, parameter: &str) -> Result<usize, CoreIrError> {
    usize::try_from(value.clone()).map_err(|_| {
        invalid_parameter(format!(
            "{parameter} must be a non-negative host-sized integer"
        ))
    })
}

fn to_i64(value: &BigInt, parameter: &str) -> Result<i64, CoreIrError> {
    i64::try_from(value.clone())
        .map_err(|_| invalid_parameter(format!("{parameter} is outside the host integer range")))
}

fn require_args(args: &[NdArrayValue], count: usize, name: &str) -> Result<(), CoreIrError> {
    if args.len() != count {
        return Err(type_error(format!(
            "{name} expects {count} operands, got {}",
            args.len()
        )));
    }
    Ok(())
}

fn as_array(value: &CoreIrValue) -> Result<NdArrayValue, CoreIrError> {
    let any = &**value as &dyn Any;
    if let Some(host) = any.downcast_ref::<NdArrayValue>() {
        return Ok(host.clone());
    }
    if let Some(arr) = any.downcast_ref::<Array>() {
        return arr.to_host();
    }
    Err(type_error("host evaluation received a non-host value"))
}

fn as_value(array: NdArrayValue) -> CoreIrValue {
    Arc::new(array) as CoreIrValue
}

fn single(array: NdArrayValue) -> Result<EvalOutput, CoreIrError> {
    Ok(EvalOutput::Single(as_value(array)))
}

fn binary(args: &[NdArrayValue], op: BinOp) -> Result<NdArrayValue, CoreIrError> {
    args[0].binary(&args[1], op).map_err(host_error)
}

fn float_unary(args: &[NdArrayValue], op: UnOp) -> Result<NdArrayValue, CoreIrError> {
    args[0].unary(op).map_err(host_error)
}

/// Provider executing the translated lax primitives over host arrays.
#[derive(Default)]
pub struct NdArrayEvalProvider;

impl JaxprEvalProvider for NdArrayEvalProvider {
    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let name = eqn.primitive().name().map_err(CoreIrError::Source)?;
        let arrays: Vec<NdArrayValue> = args.iter().map(as_array).collect::<Result<_, _>>()?;
        eval_lax_primitive(&name, &arrays, &bind_params)
    }
}

/// Evaluate one translated lax primitive over host arrays.
pub(crate) fn aval_shape(aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
    let cmp = aval
        .comparison()
        .ok_or_else(|| type_error("expected a shaped abstract value"))?;
    cmp.shape
        .iter()
        .map(|dim| to_usize(dim, "abstract shape dimension"))
        .collect()
}

fn find_dynamic_trace(
    args: &[CoreIrValue],
) -> Result<Option<TraceRef<DynamicJaxprTrace>>, CoreIrError> {
    let mut found: Option<TraceRef<DynamicJaxprTrace>> = None;
    for arg in args {
        let Some(tracer) = arg.downcast_ref::<DynamicJaxprTracer>() else {
            continue;
        };
        let trace = tracer.trace().clone();
        if !trace.is_valid() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Encountered a tracer from an invalidated DynamicJaxprTrace",
            )));
        }
        match &found {
            None => found = Some(trace),
            Some(existing) if existing.same_identity(&trace) => {}
            Some(existing) => {
                // Prefer the inner trace when one trace has the other as an ancestor.
                if trace.owner().parent_trace().is_some() && existing.owner().parent_trace().is_none()
                {
                    found = Some(trace);
                }
            }
        }
    }
    if found.is_none() {
        found = super::super::interpreters::partial_eval::current_active_dynamic_trace();
    }
    Ok(found)
}

/// Bind one lax primitive application eagerly over host arrays, or stage it
/// into the active [`DynamicJaxprTrace`] when any operand is a
/// [`DynamicJaxprTracer`].
///
/// Port-specific seam used by the `jax.numpy` and `jax.lax` layers: eager
/// concrete operands evaluate directly on [`NdArrayValue`], while traced operands
/// dispatch through [`dynamic_default_process_primitive`].
/// Stage a primitive into the active dynamic trace if any operand is traced.
/// Returns `None` for concrete operands; callers must route those through
/// StableHLO/PJRT instead of host evaluation.
pub fn trace_primitive(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<Option<Vec<CoreIrValue>>, CoreIrError> {
    let Some(trace) = find_dynamic_trace(args)? else {
        return Ok(None);
    };
    let prim = primitive
        .as_primitive()
        .ok_or_else(|| type_error("dynamic tracing requires a concrete Primitive"))?;
    let inputs = args
        .iter()
        .map(|arg| {
            if let Some(tracer) = arg.downcast_ref::<DynamicJaxprTracer>() {
                DynamicJaxprValue::Tracer(tracer.clone())
            } else {
                DynamicJaxprValue::Known(Arc::clone(arg))
            }
        })
        .collect();
    let out = dynamic_default_process_primitive(
        &trace,
        &prim,
        inputs,
        params,
        None,
        &HostPartialEvalValueProvider,
        &HostPartialEvalRuntime,
    )?;
    Ok(Some(match out {
        DynamicPrimitiveEvalOutput::Single(tracer) => {
            vec![Arc::new(tracer) as CoreIrValue]
        }
        DynamicPrimitiveEvalOutput::Multiple(tracers) => tracers
            .into_iter()
            .map(|tracer| Arc::new(tracer) as CoreIrValue)
            .collect(),
    }))
}

pub fn eval_primitive_host(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if let Some(out) = trace_primitive(primitive, args, params.clone())? {
        return Ok(out);
    }
    let name = primitive.name().map_err(CoreIrError::Source)?;
    let arrays: Vec<NdArrayValue> = args.iter().map(as_array).collect::<Result<_, _>>()?;
    let out = eval_lax_primitive(&name, &arrays, &params)?;
    Ok(match out {
        EvalOutput::Single(value) => vec![value],
        EvalOutput::Multiple(values) => values,
    })
}

pub fn host_shape(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    let any = &**value as &dyn Any;
    if let Some(tracer) = any.downcast_ref::<DynamicJaxprTracer>() {
        return aval_shape(&tracer.aval());
    }
    if let Some(arr) = any.downcast_ref::<Array>() {
        return Ok(arr.shape().to_vec());
    }
    Ok(as_array(value)?.shape().to_vec())
}

/// Read back a host array from an evaluated value.
pub fn value_as_ndarray_host(value: &CoreIrValue) -> Result<NdArrayValue, CoreIrError> {
    as_array(value)
}

/// Host implementation of `lax.sort`: lexicographic ordering on the first
/// `num_keys` operands, applied per lane along `axis`.

mod dispatch;
mod host_kernels;

pub(crate) use self::dispatch::{HostPartialEvalRuntime, HostPartialEvalValueProvider};
use self::dispatch::eval_lax_primitive;
use self::host_kernels::*;
