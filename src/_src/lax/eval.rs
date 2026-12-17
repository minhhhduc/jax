//! Host-array execution provider for the translated `lax` primitives.
//!
//! Port-specific seam (no upstream counterpart): `JaxprEvalProvider` binds the
//! lax primitives translated in [`super::lax`] to the host-array substrate so
//! jaxprs can be evaluated end-to-end without a native backend. This is the
//! reference execution path, not a replacement for PJRT/XLA lowering; the
//! primitives without host implementations (reduce/reduce_window/conv/gather/
//! scatter and the control-flow calls) report an explicit provider error.

use std::any::Any;
use std::sync::Arc;

use num_bigint::BigInt;

use super::super::core::{
    CoreIrError, CoreIrValue, EvalOutput, JaxprEqn, JaxprEvalProvider, JaxprParams, PrimitiveRef,
    SourceError, SourceErrorClass,
};
use super::super::dtypes::DType;
use super::super::host_array::{BinOp, HostArray, HostArrayError, HostScalar, UnOp};
use super::super::lax_reference as reference;
use super::super::source_info_util::{NameStack, SourceInfo};
use super::lax::{
    param_dimension_numbers, param_dtype, param_int, param_ints, param_padding_config,
};

fn provider_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn host_error(error: HostArrayError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        error.to_string(),
    ))
}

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

fn require_args(args: &[HostArray], count: usize, name: &str) -> Result<(), CoreIrError> {
    if args.len() != count {
        return Err(provider_error(format!(
            "{name} expects {count} operands, got {}",
            args.len()
        )));
    }
    Ok(())
}

fn as_array(value: &CoreIrValue) -> Result<HostArray, CoreIrError> {
    (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .cloned()
        .ok_or_else(|| provider_error("host evaluation received a non-host value"))
}

fn as_value(array: HostArray) -> CoreIrValue {
    Arc::new(array) as CoreIrValue
}

fn single(array: HostArray) -> Result<EvalOutput, CoreIrError> {
    Ok(EvalOutput::Single(as_value(array)))
}

fn binary(args: &[HostArray], op: BinOp) -> Result<HostArray, CoreIrError> {
    args[0].binary(&args[1], op).map_err(host_error)
}

fn float_unary(args: &[HostArray], op: UnOp) -> Result<HostArray, CoreIrError> {
    args[0].unary(op).map_err(host_error)
}

/// Provider executing the translated lax primitives over host arrays.
#[derive(Default)]
pub struct HostArrayEvalProvider;

impl JaxprEvalProvider for HostArrayEvalProvider {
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
        let arrays: Vec<HostArray> = args.iter().map(as_array).collect::<Result<_, _>>()?;
        eval_lax_primitive(&name, &arrays, &bind_params)
    }
}

/// Evaluate one translated lax primitive over host arrays.
fn eval_lax_primitive(
    name: &str,
    arrays: &[HostArray],
    params: &JaxprParams,
) -> Result<EvalOutput, CoreIrError> {
    match name {
        "add" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Add)?)
        }
        "subtract" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Subtract)?)
        }
        "mul" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Multiply)?)
        }
        "div" => {
            require_args(arrays, 2, name)?;
            single(reference::div(&arrays[0], &arrays[1]).map_err(host_error)?)
        }
        "rem" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Remainder)?)
        }
        "max" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Maximum)?)
        }
        "min" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Minimum)?)
        }
        "eq" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Equal)?)
        }
        "ne" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::NotEqual)?)
        }
        "ge" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::GreaterEqual)?)
        }
        "gt" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Greater)?)
        }
        "le" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::LessEqual)?)
        }
        "lt" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Less)?)
        }
        "and" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::BitwiseAnd)?)
        }
        "or" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::BitwiseOr)?)
        }
        "xor" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::BitwiseXor)?)
        }
        "atan2" => {
            require_args(arrays, 2, name)?;
            single(reference::atan2(&arrays[0], &arrays[1]).map_err(host_error)?)
        }
        "shift_left" | "shift_right_arithmetic" => {
            Err(provider_error(format!("{name} has no host implementation")))
        }
        "abs" => {
            require_args(arrays, 1, name)?;
            single(reference::abs(&arrays[0]).map_err(host_error)?)
        }
        "neg" => {
            require_args(arrays, 1, name)?;
            single(reference::neg(&arrays[0]).map_err(host_error)?)
        }
        "sign" => {
            require_args(arrays, 1, name)?;
            single(reference::sign(&arrays[0]).map_err(host_error)?)
        }
        "square" => {
            require_args(arrays, 1, name)?;
            single(reference::square(&arrays[0]).map_err(host_error)?)
        }
        "reciprocal" => {
            require_args(arrays, 1, name)?;
            single(reference::reciprocal(&arrays[0]).map_err(host_error)?)
        }
        "exp" => {
            require_args(arrays, 1, name)?;
            single(reference::exp(&arrays[0]).map_err(host_error)?)
        }
        "exp2" => {
            require_args(arrays, 1, name)?;
            single(reference::exp2(&arrays[0]).map_err(host_error)?)
        }
        "expm1" => {
            require_args(arrays, 1, name)?;
            single(reference::expm1(&arrays[0]).map_err(host_error)?)
        }
        "log" => {
            require_args(arrays, 1, name)?;
            single(reference::log(&arrays[0]).map_err(host_error)?)
        }
        "log1p" => {
            require_args(arrays, 1, name)?;
            single(reference::log1p(&arrays[0]).map_err(host_error)?)
        }
        "log2" => {
            require_args(arrays, 1, name)?;
            single(reference::log2(&arrays[0]).map_err(host_error)?)
        }
        "sqrt" => {
            require_args(arrays, 1, name)?;
            single(reference::sqrt(&arrays[0]).map_err(host_error)?)
        }
        "cbrt" => {
            require_args(arrays, 1, name)?;
            single(reference::cbrt(&arrays[0]).map_err(host_error)?)
        }
        "floor" => {
            require_args(arrays, 1, name)?;
            single(reference::floor(&arrays[0]).map_err(host_error)?)
        }
        "ceil" => {
            require_args(arrays, 1, name)?;
            single(reference::ceil(&arrays[0]).map_err(host_error)?)
        }
        "is_finite" => {
            require_args(arrays, 1, name)?;
            single(reference::is_finite(&arrays[0]).map_err(host_error)?)
        }
        "tanh" => {
            require_args(arrays, 1, name)?;
            single(reference::tanh(&arrays[0]).map_err(host_error)?)
        }
        "sin" => {
            require_args(arrays, 1, name)?;
            single(reference::sin(&arrays[0]).map_err(host_error)?)
        }
        "cos" => {
            require_args(arrays, 1, name)?;
            single(reference::cos(&arrays[0]).map_err(host_error)?)
        }
        "tan" => {
            require_args(arrays, 1, name)?;
            single(reference::tan(&arrays[0]).map_err(host_error)?)
        }
        "asin" => {
            require_args(arrays, 1, name)?;
            single(reference::asin(&arrays[0]).map_err(host_error)?)
        }
        "acos" => {
            require_args(arrays, 1, name)?;
            single(reference::acos(&arrays[0]).map_err(host_error)?)
        }
        "atan" => {
            require_args(arrays, 1, name)?;
            single(reference::atan(&arrays[0]).map_err(host_error)?)
        }
        "sinh" => {
            require_args(arrays, 1, name)?;
            single(reference::sinh(&arrays[0]).map_err(host_error)?)
        }
        "cosh" => {
            require_args(arrays, 1, name)?;
            single(reference::cosh(&arrays[0]).map_err(host_error)?)
        }
        "asinh" => {
            require_args(arrays, 1, name)?;
            single(reference::asinh(&arrays[0]).map_err(host_error)?)
        }
        "acosh" => {
            require_args(arrays, 1, name)?;
            single(reference::acosh(&arrays[0]).map_err(host_error)?)
        }
        "atanh" => {
            require_args(arrays, 1, name)?;
            single(reference::atanh(&arrays[0]).map_err(host_error)?)
        }
        "conj" => {
            require_args(arrays, 1, name)?;
            single(reference::conj(&arrays[0]).map_err(host_error)?)
        }
        "real" => {
            require_args(arrays, 1, name)?;
            single(reference::real(&arrays[0]).map_err(host_error)?)
        }
        "imag" => {
            require_args(arrays, 1, name)?;
            single(reference::imag(&arrays[0]).map_err(host_error)?)
        }
        "bitwise_not" => {
            require_args(arrays, 1, name)?;
            single(float_unary(arrays, UnOp::BitwiseNot)?)
        }
        "population_count" => {
            require_args(arrays, 1, name)?;
            single(reference::population_count(&arrays[0]).map_err(host_error)?)
        }
        "clz" => {
            require_args(arrays, 1, name)?;
            single(reference::clz(&arrays[0]).map_err(host_error)?)
        }
        "not" => {
            require_args(arrays, 1, name)?;
            single(float_unary(arrays, UnOp::BitwiseNot)?)
        }
        "pow" => {
            require_args(arrays, 2, name)?;
            single(binary(arrays, BinOp::Power)?)
        }
        "convert_element_type" => {
            require_args(arrays, 1, name)?;
            let dtype = param_dtype(params, "new_dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("convert_element_type requires new_dtype"))?;
            single(arrays[0].cast(dtype).map_err(host_error)?)
        }
        "bitcast_convert_type" => {
            require_args(arrays, 1, name)?;
            let dtype = param_dtype(params, "new_dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("bitcast_convert_type requires new_dtype"))?;
            single(reference::bitcast_convert_type(&arrays[0], dtype).map_err(host_error)?)
        }
        "reshape" => {
            require_args(arrays, 1, name)?;
            let new_sizes = param_ints(params, "new_sizes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("reshape requires new_sizes"))?;
            let dimensions = param_ints(params, "dimensions").map_err(CoreIrError::Source)?;
            let shape: Vec<isize> = new_sizes
                .iter()
                .map(|dim| to_i64(dim, "reshape dimension").map(|value| value as isize))
                .collect::<Result<_, _>>()?;
            let permuted = match dimensions {
                None => arrays[0].clone(),
                Some(dimensions) => arrays[0]
                    .transpose(Some(
                        &dimensions
                            .iter()
                            .map(|dim| to_usize(dim, "reshape permutation"))
                            .collect::<Result<Vec<_>, _>>()?,
                    ))
                    .map_err(host_error)?,
            };
            single(permuted.reshape(&shape).map_err(host_error)?)
        }
        "broadcast_in_dim" => {
            require_args(arrays, 1, name)?;
            let shape = param_ints(params, "shape")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("broadcast_in_dim requires shape"))?;
            let dims = param_ints(params, "broadcast_dimensions")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default();
            let shape: Vec<usize> = shape
                .iter()
                .map(|dim| to_usize(dim, "broadcast dimension"))
                .collect::<Result<_, _>>()?;
            let dims: Vec<usize> = dims
                .iter()
                .map(|dim| to_usize(dim, "broadcast dimension index"))
                .collect::<Result<_, _>>()?;
            single(reference::broadcast_in_dim(&arrays[0], &shape, &dims).map_err(host_error)?)
        }
        "transpose" => {
            require_args(arrays, 1, name)?;
            let permutation = param_ints(params, "permutation")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("transpose requires permutation"))?;
            let permutation: Vec<usize> = permutation
                .iter()
                .map(|dim| to_usize(dim, "transpose permutation"))
                .collect::<Result<_, _>>()?;
            single(
                arrays[0]
                    .transpose(Some(&permutation))
                    .map_err(host_error)?,
            )
        }
        "rev" => {
            require_args(arrays, 1, name)?;
            let dimensions = param_ints(params, "dimensions")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default();
            let dimensions: Vec<usize> = dimensions
                .iter()
                .map(|dim| to_usize(dim, "reverse dimension"))
                .collect::<Result<_, _>>()?;
            single(arrays[0].flip(&dimensions).map_err(host_error)?)
        }
        "slice" => {
            require_args(arrays, 1, name)?;
            let starts = param_ints(params, "start_indices")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("slice requires start_indices"))?;
            let limits = param_ints(params, "limit_indices")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("slice requires limit_indices"))?;
            let strides = param_ints(params, "strides").map_err(CoreIrError::Source)?;
            let starts: Vec<i64> = starts
                .iter()
                .map(|value| to_i64(value, "slice start index"))
                .collect::<Result<_, _>>()?;
            let limits: Vec<i64> = limits
                .iter()
                .map(|value| to_i64(value, "slice limit index"))
                .collect::<Result<_, _>>()?;
            let strides: Option<Vec<i64>> = strides
                .map(|strides| {
                    strides
                        .iter()
                        .map(|value| to_i64(value, "slice stride"))
                        .collect::<Result<_, _>>()
                })
                .transpose()?;
            single(
                reference::slice(&arrays[0], &starts, &limits, strides.as_deref())
                    .map_err(host_error)?,
            )
        }
        "dynamic_slice" => {
            if arrays.len() < 2 {
                return Err(provider_error(
                    "dynamic_slice expects an operand and starts",
                ));
            }
            let sizes = param_ints(params, "slice_sizes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("dynamic_slice requires slice_sizes"))?;
            let sizes: Vec<usize> = sizes
                .iter()
                .map(|dim| to_usize(dim, "dynamic slice size"))
                .collect::<Result<_, _>>()?;
            let mut starts = Vec::with_capacity(sizes.len());
            for start in &arrays[1..] {
                let value = start.to_bigint().map_err(host_error)?;
                starts.push(to_i64(&value, "dynamic slice start")?);
            }
            single(reference::dynamic_slice(&arrays[0], &starts, &sizes).map_err(host_error)?)
        }
        "dynamic_update_slice" => {
            if arrays.len() < 3 {
                return Err(provider_error(
                    "dynamic_update_slice expects operand, update, and starts",
                ));
            }
            let mut starts = Vec::with_capacity(arrays.len() - 2);
            for start in &arrays[2..] {
                let value = start.to_bigint().map_err(host_error)?;
                starts.push(to_i64(&value, "dynamic update slice start")?);
            }
            single(
                reference::dynamic_update_slice(&arrays[0], &arrays[1], &starts)
                    .map_err(host_error)?,
            )
        }
        "pad" => {
            require_args(arrays, 2, name)?;
            let config = param_padding_config(params, "padding_config")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("pad requires padding_config"))?;
            let config: Vec<(i64, i64, i64)> = config
                .into_iter()
                .map(|(low, high, interior)| {
                    Ok((
                        to_i64(&low, "pad low")?,
                        to_i64(&high, "pad high")?,
                        to_i64(&interior, "pad interior")?,
                    ))
                })
                .collect::<Result<_, CoreIrError>>()?;
            let padding_value = arrays[1].scalar_value().map_err(host_error)?;
            single(reference::pad(&arrays[0], padding_value, &config).map_err(host_error)?)
        }
        "concatenate" => {
            if arrays.is_empty() {
                return Err(provider_error("concatenate expects at least one operand"));
            }
            let dimension = param_int(params, "dimension")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("concatenate requires dimension"))?;
            let dimension = to_usize(&dimension, "concatenate dimension")?;
            single(HostArray::concatenate(arrays, dimension).map_err(host_error)?)
        }
        "squeeze" => {
            require_args(arrays, 1, name)?;
            let shape = arrays[0].shape().to_vec();
            let dimensions = param_ints(params, "dimensions")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default();
            let removed: Vec<usize> = dimensions
                .iter()
                .map(|dim| to_usize(dim, "squeeze dimension"))
                .collect::<Result<_, _>>()?;
            let target: Vec<isize> = shape
                .iter()
                .enumerate()
                .filter(|(index, _)| !removed.contains(index))
                .map(|(_, dim)| *dim as isize)
                .collect();
            single(arrays[0].reshape(&target).map_err(host_error)?)
        }
        "split" => {
            require_args(arrays, 1, name)?;
            let sizes = param_ints(params, "sizes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("split requires sizes"))?;
            let axis = param_int(params, "axis")
                .map_err(CoreIrError::Source)?
                .unwrap_or_else(|| BigInt::from(0));
            let axis = to_usize(&axis, "split axis")?;
            if axis >= arrays[0].shape().len() {
                return Err(invalid_parameter(format!(
                    "split axis {axis} is out of bounds for rank {}",
                    arrays[0].shape().len()
                )));
            }
            let sizes: Vec<usize> = sizes
                .iter()
                .map(|dim| to_usize(dim, "split size"))
                .collect::<Result<_, _>>()?;
            let mut outputs = Vec::with_capacity(sizes.len());
            let mut offset = 0usize;
            for size in sizes {
                let mut ranges: Vec<(usize, usize)> =
                    arrays[0].shape().iter().map(|dim| (0usize, *dim)).collect();
                ranges[axis] = (offset, offset + size);
                outputs.push(as_value(
                    arrays[0].slice_ranges(&ranges).map_err(host_error)?,
                ));
                offset += size;
            }
            Ok(EvalOutput::Multiple(outputs))
        }
        "iota" => {
            require_args(arrays, 0, name)?;
            let shape = param_ints(params, "shape")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("iota requires shape"))?;
            let dtype = param_dtype(params, "dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("iota requires dtype"))?;
            let dimension = param_int(params, "dimension")
                .map_err(CoreIrError::Source)?
                .unwrap_or_else(|| BigInt::from(0));
            single(host_iota(&shape, dtype, dimension)?)
        }
        "select_n" => {
            if arrays.len() < 2 {
                return Err(provider_error("select requires at least one case"));
            }
            let which = arrays[0].clone();
            let cases = &arrays[1..];
            single(host_select(&which, cases)?)
        }
        "clamp" => {
            require_args(arrays, 3, name)?;
            single(reference::clamp(&arrays[0], &arrays[1], &arrays[2]).map_err(host_error)?)
        }
        "with_memory_space_constraint" => {
            require_args(arrays, 1, name)?;
            single(arrays[0].clone())
        }
        "broadcast_to" => {
            require_args(arrays, 1, name)?;
            let shape = param_ints(params, "shape")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("broadcast_to requires shape"))?;
            let shape: Vec<usize> = shape
                .iter()
                .map(|dim| to_usize(dim, "broadcast_to shape"))
                .collect::<Result<_, _>>()?;
            single(arrays[0].broadcast_to(&shape).map_err(host_error)?)
        }
        "remat" => {
            let jaxpr = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("jaxpr")
                .and_then(|value| value.downcast_ref::<super::super::core::Jaxpr>().cloned())
                .ok_or_else(|| provider_error("remat requires a jaxpr parameter"))?;
            let consts = jaxpr
                .consts()
                .read()
                .expect("Jaxpr consts lock poisoned")
                .clone();
            let values: Vec<CoreIrValue> = arrays
                .iter()
                .cloned()
                .map(|array| Arc::new(array) as CoreIrValue)
                .collect();
            let mut provider = HostArrayEvalProvider;
            let outs =
                super::super::core::eval_jaxpr(&jaxpr, &consts, &values, false, &mut provider)
                    .map_err(|error| match error {
                        super::super::core::JaxprError::Core(error) => error,
                        other => provider_error(other.to_string()),
                    })?;
            Ok(EvalOutput::Multiple(outs))
        }
        "name" => {
            require_args(arrays, 1, name)?;
            single(arrays[0].clone())
        }
        "argmax" | "argmin" => {
            require_args(arrays, 1, name)?;
            let axes = param_ints(params, "axes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("argmin/argmax requires axes"))?;
            if axes.len() != 1 {
                return Err(provider_error("argmin/argmax requires exactly one axis"));
            }
            let axis = to_usize(&axes[0], "argmin/argmax axis")?;
            let index_dtype = param_dtype(params, "index_dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("argmin/argmax requires index_dtype"))?;
            let op = if name == "argmax" {
                super::super::host_array::ArgReduceOp::Max
            } else {
                super::super::host_array::ArgReduceOp::Min
            };
            let reduced = arrays[0].argreduce(op, axis).map_err(host_error)?;
            single(reduced.cast(index_dtype).map_err(host_error)?)
        }
        "dot_general" => {
            require_args(arrays, 2, name)?;
            let dimension_numbers = param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            single(
                reference::dot_general(&arrays[0], &arrays[1], &dimension_numbers)
                    .map_err(host_error)?,
            )
        }
        "reduce" | "reduce_window" | "conv_general_dilated" | "gather" | "scatter" => {
            Err(provider_error(format!(
                "{name} has no host execution path; use the native backend"
            )))
        }
        other => Err(provider_error(format!(
            "primitive {other} is not implemented by the host evaluation provider"
        ))),
    }
}

/// Bind one lax primitive application eagerly over host arrays.
///
/// Port-specific seam used by the eager `jax.numpy` layer before lowering
/// exists: argument conversion and result unpacking match the jaxpr evaluator.
pub fn eval_primitive_host(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let name = primitive.name().map_err(CoreIrError::Source)?;
    let arrays: Vec<HostArray> = args.iter().map(as_array).collect::<Result<_, _>>()?;
    let out = eval_lax_primitive(&name, &arrays, &params)?;
    Ok(match out {
        EvalOutput::Single(value) => vec![value],
        EvalOutput::Multiple(values) => values,
    })
}

fn host_iota(shape: &[BigInt], dtype: DType, dimension: BigInt) -> Result<HostArray, CoreIrError> {
    let shape: Vec<usize> = shape
        .iter()
        .map(|dim| to_usize(dim, "iota shape dimension"))
        .collect::<Result<_, _>>()?;
    let dimension = to_usize(&dimension, "iota dimension")?;
    if dimension >= shape.len() {
        return Err(invalid_parameter(format!(
            "iota dimension {dimension} is out of bounds for rank {}",
            shape.len()
        )));
    }
    let size: usize = shape.iter().product();
    let strides = super::super::host_array::row_major_strides(&shape);
    let mut values = Vec::with_capacity(size);
    for flat in 0..size {
        let coordinate = if *strides.get(dimension).unwrap_or(&0) == 0 {
            0
        } else {
            (flat / strides[dimension]) % shape[dimension].max(1)
        };
        values.push(super::super::host_array::Num::I(coordinate as i128));
    }
    HostArray::from_storage(
        shape.clone(),
        super::super::host_array::nums_to_storage(&values, dtype),
    )
    .map_err(host_error)
}

fn host_select(which: &HostArray, cases: &[HostArray]) -> Result<HostArray, CoreIrError> {
    if cases.is_empty() {
        return Err(provider_error("select requires at least one case"));
    }
    let mut result = cases[0].clone();
    let bool_predicate = which.dtype() == DType::Bool;
    if bool_predicate {
        if cases.len() > 2 {
            return Err(provider_error(
                "select with boolean `which` cannot have > 2 cases.",
            ));
        }
        if cases.len() == 2 {
            result = HostArray::where_select(which, &cases[0], &cases[1]).map_err(host_error)?;
        }
        return Ok(result);
    }
    let predicate = which.cast(DType::Int64).map_err(host_error)?;
    for (index, case) in cases.iter().enumerate().skip(1) {
        let selected = predicate
            .binary(
                &HostArray::scalar(HostScalar::I64(index as i64)).map_err(host_error)?,
                BinOp::Equal,
            )
            .map_err(host_error)?;
        result = HostArray::where_select(&selected, case, &result).map_err(host_error)?;
    }
    Ok(result)
}

/// Shape of a host-array value (binding helper for the public `lax` API).
pub fn host_shape(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    Ok(as_array(value)?.shape().to_vec())
}

/// Read back a host array from an evaluated value.
pub fn value_as_host_array(value: &CoreIrValue) -> Result<HostArray, CoreIrError> {
    as_array(value)
}
