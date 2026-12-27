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

use crate::_src::array::Array;
use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, JaxprConstructionRuntime, JaxprEqn,
    JaxprEqnContext, JaxprEqnContextProvider, JaxprEvalProvider, JaxprParams, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass, TraceRef,
};
use super::super::dtypes::DType;
use super::super::host_array::{BinOp, HostArray, HostArrayError, HostScalar, UnOp};
use super::super::interpreters::partial_eval::{
    DynamicJaxprTrace, DynamicJaxprTracer, DynamicJaxprValue, DynamicPrimitiveEvalOutput,
    PartialEvalRuntime, PartialEvalValueProvider, dynamic_default_process_primitive,
};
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
    let any = &**value as &dyn Any;
    if let Some(host) = any.downcast_ref::<HostArray>() {
        return Ok(host.clone());
    }
    if let Some(arr) = any.downcast_ref::<Array>() {
        return arr.to_host();
    }
    Err(provider_error("host evaluation received a non-host value"))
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
        "select" => {
            require_args(arrays, 3, name)?;
            single(reference::select(&arrays[0], &arrays[1], &arrays[2]).map_err(host_error)?)
        }
        "rem" => {
            require_args(arrays, 2, name)?;
            single(reference::rem(&arrays[0], &arrays[1]).map_err(host_error)?)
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
        "shift_left" | "shift_right_arithmetic" | "shift_right_logical" => {
            use crate::_src::host_array::{HostStorage, broadcast_shapes};
            require_args(arrays, 2, name)?;
            let shape = broadcast_shapes(arrays[0].shape(), arrays[1].shape()).map_err(host_error)?;
            let lhs_arr = arrays[0].broadcast_to(&shape).map_err(host_error)?;
            let rhs_arr = arrays[1].broadcast_to(&shape).map_err(host_error)?;
            let storage = match (lhs_arr.storage(), rhs_arr.storage()) {
                (HostStorage::I32(lhs), HostStorage::I32(rhs)) => {
                    let out = lhs
                        .iter()
                        .zip(rhs.iter())
                        .map(|(&x, &s)| match name {
                            "shift_left" => {
                                if !(0..32).contains(&s) { 0 } else { x.wrapping_shl(s as u32) }
                            }
                            "shift_right_arithmetic" => {
                                if s < 0 { 0 } else if s >= 32 { x >> 31 } else { x.wrapping_shr(s as u32) }
                            }
                            _ => {
                                if !(0..32).contains(&s) { 0 } else { ((x as u32).wrapping_shr(s as u32)) as i32 }
                            }
                        })
                        .collect();
                    HostStorage::I32(out)
                }
                (HostStorage::I64(lhs), HostStorage::I64(rhs)) => {
                    let out = lhs
                        .iter()
                        .zip(rhs.iter())
                        .map(|(&x, &s)| match name {
                            "shift_left" => {
                                if !(0..64).contains(&s) { 0 } else { x.wrapping_shl(s as u32) }
                            }
                            "shift_right_arithmetic" => {
                                if s < 0 { 0 } else if s >= 64 { x >> 63 } else { x.wrapping_shr(s as u32) }
                            }
                            _ => {
                                if !(0..64).contains(&s) { 0 } else { ((x as u64).wrapping_shr(s as u32)) as i64 }
                            }
                        })
                        .collect();
                    HostStorage::I64(out)
                }
                (HostStorage::U32(lhs), HostStorage::U32(rhs)) => {
                    let out = lhs
                        .iter()
                        .zip(rhs.iter())
                        .map(|(&x, &s)| {
                            if s >= 32 { 0 } else if name == "shift_left" { x.wrapping_shl(s) } else { x.wrapping_shr(s) }
                        })
                        .collect();
                    HostStorage::U32(out)
                }
                (HostStorage::U64(lhs), HostStorage::U64(rhs)) => {
                    let out = lhs
                        .iter()
                        .zip(rhs.iter())
                        .map(|(&x, &s)| {
                            if s >= 64 { 0 } else if name == "shift_left" { x.wrapping_shl(s as u32) } else { x.wrapping_shr(s as u32) }
                        })
                        .collect();
                    HostStorage::U64(out)
                }
                _ => {
                    return Err(provider_error(format!(
                        "{name} supports matching I32/I64/U32/U64 host arrays"
                    )));
                }
            };
            single(HostArray::from_storage(shape, storage).map_err(host_error)?)
        }
        "abs" => {
            require_args(arrays, 1, name)?;
            single(reference::abs(&arrays[0]).map_err(host_error)?)
        }
        "relu" => {
            use crate::_src::host_array::HostStorage;
            require_args(arrays, 1, name)?;
            let zero = HostArray::from_storage(
                vec![],
                match arrays[0].dtype() {
                    DType::Float64 => HostStorage::F64(vec![0.0]),
                    DType::Float32 => HostStorage::F32(vec![0.0]),
                    DType::Int64 => HostStorage::I64(vec![0]),
                    DType::Int32 => HostStorage::I32(vec![0]),
                    DType::Int16 => HostStorage::I16(vec![0]),
                    DType::Int8 => HostStorage::I8(vec![0]),
                    DType::Uint64 => HostStorage::U64(vec![0]),
                    DType::Uint32 => HostStorage::U32(vec![0]),
                    DType::Uint16 => HostStorage::U16(vec![0]),
                    DType::Uint8 => HostStorage::U8(vec![0]),
                    _ => HostStorage::F32(vec![0.0]),
                },
            )
            .map_err(host_error)?;
            single(reference::max(&arrays[0], &zero).map_err(host_error)?)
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
        "round" => {
            require_args(arrays, 1, name)?;
            use super::super::host_array::HostStorage;
            use num_complex::{Complex32, Complex64};
            let arr = &arrays[0];
            let storage = match arr.storage() {
                HostStorage::F32(v) => HostStorage::F32(v.iter().map(|a: &f32| a.round()).collect()),
                HostStorage::F64(v) => HostStorage::F64(v.iter().map(|a: &f64| a.round()).collect()),
                HostStorage::C64(v) => HostStorage::C64(
                    v.iter()
                        .map(|c| Complex32::new(c.re.round(), c.im.round()))
                        .collect(),
                ),
                HostStorage::C128(v) => HostStorage::C128(
                    v.iter()
                        .map(|c| Complex64::new(c.re.round_ties_even(), c.im.round_ties_even()))
                        .collect(),
                ),
                other => other.clone(),
            };
            single(HostArray::from_storage(arr.shape().to_vec(), storage).map_err(host_error)?)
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
        "complex" => {
            require_args(arrays, 2, name)?;
            single(reference::complex(&arrays[0], &arrays[1]).map_err(host_error)?)
        }
        "logistic" => {
            require_args(arrays, 1, name)?;
            single(reference::logistic(&arrays[0]).map_err(host_error)?)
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
            if let Some(result) = fast_dot_general(&arrays[0], &arrays[1], &dimension_numbers) {
                single(result?)
            } else {
                single(
                    reference::dot_general(&arrays[0], &arrays[1], &dimension_numbers)
                        .map_err(host_error)?,
                )
            }
        }
        "empty" => {
            if !arrays.is_empty() {
                return Err(provider_error("empty takes no operands"));
            }
            let shape: Vec<usize> = param_ints(params, "shape")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default()
                .iter()
                .map(|dim| to_usize(dim, "shape dimension"))
                .collect::<Result<_, _>>()?;
            let dtype = super::lax::param_dtype(params, "dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("empty requires a dtype"))?;
            single(
                HostArray::zeros(shape, dtype)
                    .map_err(|error| provider_error(error.to_string()))?,
            )
        }
        "scaled_dot" => {
            require_args(arrays, 4, name)?;
            let dimension_numbers = param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let preferred =
                super::lax::param_dtype(params, "preferred_element_type").map_err(CoreIrError::Source)?;
            let values: Vec<CoreIrValue> = arrays
                .iter()
                .cloned()
                .map(|array| Arc::new(array) as CoreIrValue)
                .collect();
            let out = super::scaled_dot::scaled_dot_impl(
                &values[0],
                &values[1],
                &values[2],
                &values[3],
                &dimension_numbers,
                preferred,
            )?;
            single(as_array(&out)?)
        }
        "sort" => {
            if arrays.is_empty() {
                return Err(provider_error("sort requires at least one operand"));
            }
            let dimension = param_int(params, "dimension")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<isize>().unwrap_or(-1))
                .unwrap_or(-1);
            let num_keys = param_int(params, "num_keys")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<usize>().unwrap_or(1))
                .unwrap_or(1);
            let rank = arrays[0].shape().len() as isize;
            if rank == 0 {
                return Err(provider_error("sort requires a non-scalar operand"));
            }
            let axis = if dimension < 0 {
                (rank + dimension) as usize
            } else {
                dimension as usize
            };
            if axis >= rank as usize {
                return Err(provider_error(format!(
                    "sort: dimension {dimension} is out of bounds for rank {rank}"
                )));
            }
            let shape = arrays[0].shape().to_vec();
            if arrays.iter().any(|array| array.shape() != shape.as_slice()) {
                let shapes = arrays
                    .iter()
                    .map(|array| {
                        format!(
                            "({})",
                            array
                                .shape()
                                .iter()
                                .map(|dim| dim.to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("Arguments to sort must have equal shapes, got: {shapes}"),
                )));
            }
            if num_keys == 0 || num_keys > arrays.len() {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "num_keys={num_keys} must be between 1 and len(operand)={}",
                        arrays.len()
                    ),
                )));
            }
            let sorted = host_sort(arrays, axis, num_keys)?;
            Ok(EvalOutput::Multiple(
                sorted
                    .into_iter()
                    .map(|array| Arc::new(array) as CoreIrValue)
                    .collect(),
            ))
        }
        "gather" => {
            require_args(arrays, 2, name)?;
            let numbers = super::lax::gather_numbers(params).map_err(CoreIrError::Source)?;
            let slice_sizes = param_ints(params, "slice_sizes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("gather requires slice_sizes"))?;
            let slice_sizes: Vec<usize> = slice_sizes
                .iter()
                .map(|dim| to_usize(dim, "gather slice size"))
                .collect::<Result<_, _>>()?;
            let mode = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("mode")
                .map(|value| {
                    let any = &**value as &dyn std::any::Any;
                    any.downcast_ref::<String>()
                        .cloned()
                        .or_else(|| {
                            any.downcast_ref::<super::lax::GatherScatterMode>()
                                .map(|mode| mode.as_str().to_owned())
                        })
                        .unwrap_or_else(|| "promise_in_bounds".to_owned())
                })
                .unwrap_or_else(|| "promise_in_bounds".to_owned());
            let fill_value = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("fill_value")
                .and_then(|value| {
                    (&**value as &dyn std::any::Any)
                        .downcast_ref::<HostArray>()
                        .cloned()
                });
            single(host_gather(
                &arrays[0],
                &arrays[1],
                &numbers,
                &slice_sizes,
                &mode,
                fill_value.as_ref(),
            )?)
        }
        "scatter" => {
            require_args(arrays, 3, name)?;
            let numbers = super::lax::scatter_numbers(params).map_err(CoreIrError::Source)?;
            let combine = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("update_kind")
                .and_then(|value| {
                    (&**value as &dyn std::any::Any)
                        .downcast_ref::<String>()
                        .cloned()
                })
                .unwrap_or_else(|| "update".to_owned());
            let mode = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("mode")
                .map(|value| {
                    let any = &**value as &dyn std::any::Any;
                    any.downcast_ref::<String>()
                        .cloned()
                        .or_else(|| {
                            any.downcast_ref::<super::lax::GatherScatterMode>()
                                .map(|mode| mode.as_str().to_owned())
                        })
                        .unwrap_or_else(|| "promise_in_bounds".to_owned())
                })
                .unwrap_or_else(|| "promise_in_bounds".to_owned());
            single(host_scatter(
                &arrays[0], &arrays[1], &arrays[2], &numbers, &combine, &mode,
            )?)
        }
        "cond" => {
            if arrays.is_empty() {
                return Err(provider_error("cond requires a branch index"));
            }
            let branches = super::lax::read_branches(params).map_err(CoreIrError::Source)?;
            let index = match arrays[0].storage() {
                super::super::host_array::HostStorage::I32(values) => {
                    values.first().copied().unwrap_or(0) as usize
                }
                super::super::host_array::HostStorage::I64(values) => {
                    values.first().copied().unwrap_or(0) as usize
                }
                other => {
                    return Err(provider_error(format!(
                        "cond branch index must be an integer, got {other:?}"
                    )));
                }
            };
            let branch = branches.get(index).ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "branch index {index} is out of range for {} branches",
                        branches.len()
                    ),
                ))
            })?;
            let outs = eval_host_jaxpr(branch, &arrays[1..])?;
            Ok(EvalOutput::Multiple(
                outs.into_iter()
                    .map(|array| Arc::new(array) as CoreIrValue)
                    .collect(),
            ))
        }
        "while" => {
            let cond_jaxpr =
                super::lax::read_jaxpr_param(params, "cond_jaxpr").map_err(CoreIrError::Source)?;
            let body_jaxpr =
                super::lax::read_jaxpr_param(params, "body_jaxpr").map_err(CoreIrError::Source)?;
            let cond_nconsts = param_int(params, "cond_nconsts")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
                .unwrap_or(0);
            let body_nconsts = param_int(params, "body_nconsts")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
                .unwrap_or(0);
            if arrays.len() < cond_nconsts + body_nconsts {
                return Err(provider_error(
                    "while requires cond consts, body consts and the carry",
                ));
            }
            let (cond_consts, rest) = arrays.split_at(cond_nconsts);
            let (body_consts, carry) = rest.split_at(body_nconsts);
            let mut carry: Vec<HostArray> = carry.to_vec();
            loop {
                let mut cond_args: Vec<HostArray> = cond_consts.to_vec();
                cond_args.extend(carry.iter().cloned());
                let cond_outs = eval_host_jaxpr(&cond_jaxpr, &cond_args)?;
                let pred = match cond_outs.first().map(|array| array.storage()) {
                    Some(super::super::host_array::HostStorage::Bool(values)) => {
                        values.first().copied().unwrap_or(false)
                    }
                    other => {
                        return Err(provider_error(format!(
                            "while cond jaxpr must return a boolean, got {other:?}"
                        )));
                    }
                };
                if !pred {
                    break;
                }
                let mut body_args: Vec<HostArray> = body_consts.to_vec();
                body_args.extend(carry.iter().cloned());
                carry = eval_host_jaxpr(&body_jaxpr, &body_args)?;
            }
            Ok(EvalOutput::Multiple(
                carry
                    .into_iter()
                    .map(|array| Arc::new(array) as CoreIrValue)
                    .collect(),
            ))
        }
        "reduce_window" => {
            if arrays.len() < 2 || !arrays.len().is_multiple_of(2) {
                return Err(provider_error(
                    "reduce_window requires operands and init_values in equal numbers",
                ));
            }
            let n = arrays.len() / 2;
            let operands = &arrays[..n];
            let inits = &arrays[n..];
            let jaxpr =
                super::lax::read_jaxpr_param(params, "jaxpr").map_err(CoreIrError::Source)?;
            let dimensions = param_ints(params, "window_dimensions")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| provider_error("reduce_window requires window_dimensions"))?;
            let dimensions: Vec<usize> = dimensions
                .iter()
                .map(|dim| to_usize(dim, "window dimension"))
                .collect::<Result<_, _>>()?;
            let strides = match param_ints(params, "window_strides").map_err(CoreIrError::Source)? {
                Some(strides) => strides
                    .iter()
                    .map(|stride| to_usize(stride, "window stride"))
                    .collect::<Result<Vec<_>, _>>()?,
                None => vec![1; dimensions.len()],
            };
            let base_dilation =
                match param_ints(params, "base_dilation").map_err(CoreIrError::Source)? {
                    Some(values) => values
                        .iter()
                        .map(|value| to_usize(value, "base dilation"))
                        .collect::<Result<Vec<_>, _>>()?,
                    None => vec![1; dimensions.len()],
                };
            let window_dilation =
                match param_ints(params, "window_dilation").map_err(CoreIrError::Source)? {
                    Some(values) => values
                        .iter()
                        .map(|value| to_usize(value, "window dilation"))
                        .collect::<Result<Vec<_>, _>>()?,
                    None => vec![1; dimensions.len()],
                };
            let padding = super::lax::param_padding_config(params, "padding")
                .map_err(CoreIrError::Source)?
                .map(|config| {
                    config
                        .into_iter()
                        .map(|(low, high, kind)| {
                            (
                                low.to_string().parse::<i64>().unwrap_or(0),
                                high.to_string().parse::<i64>().unwrap_or(0),
                                kind.to_string().parse::<i64>().unwrap_or(0),
                            )
                        })
                        .collect::<Vec<(i64, i64, i64)>>()
                })
                .unwrap_or_else(|| vec![(0, 0, 0); dimensions.len()]);
            let outputs = host_reduce_window(
                operands,
                inits,
                WindowReducer::Jaxpr(&jaxpr),
                &dimensions,
                &strides,
                &base_dilation,
                &window_dilation,
                &padding,
            )?;
            Ok(EvalOutput::Multiple(
                outputs
                    .into_iter()
                    .map(|array| Arc::new(array) as CoreIrValue)
                    .collect(),
            ))
        }
        "triangular_solve" => {
            require_args(arrays, 2, name)?;
            let lower = params
                .read()
                .ok()
                .and_then(|g| g.get("lower").and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied()))
                .unwrap_or(true);
            let unit_diagonal = params
                .read()
                .ok()
                .and_then(|g| g.get("unit_diagonal").and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied()))
                .unwrap_or(false);
            let transpose_a = params
                .read()
                .ok()
                .and_then(|g| g.get("transpose_a").and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied()))
                .unwrap_or(false);
            let out = crate::scipy::linalg::solve_triangular_host(
                &arrays[0],
                &arrays[1],
                lower,
                transpose_a,
                unit_diagonal,
            )?;
            single(out)
        }
        "cholesky" => {
            require_args(arrays, 1, name)?;
            let input = Arc::new(arrays[0].clone()) as CoreIrValue;
            let lower = params
                .read()
                .ok()
                .and_then(|g| g.get("lower").and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied()))
                .unwrap_or(true);
            let out = crate::scipy::linalg::cholesky_host(&input, lower)?;
            let out_host = (&*out as &dyn std::any::Any)
                .downcast_ref::<HostArray>()
                .cloned()
                .ok_or_else(|| provider_error("cholesky host eval did not return a host array"))?;
            single(out_host)
        }
        "lu" => {
            require_args(arrays, 1, name)?;
            let outputs = crate::scipy::linalg::lu_host(&arrays[0])?;
            Ok(EvalOutput::Multiple(outputs.into_iter().map(as_value).collect()))
        }
        "geqp3" => {
            require_args(arrays, 2, name)?;
            let outputs =
                crate::scipy::linalg::geqp3_host(&arrays[0], &arrays[1])?;
            Ok(EvalOutput::Multiple(outputs.into_iter().map(as_value).collect()))
        }
        "geqrf" => {
            require_args(arrays, 1, name)?;
            let outputs = crate::scipy::linalg::geqrf_host(&arrays[0])?;
            Ok(EvalOutput::Multiple(outputs.into_iter().map(as_value).collect()))
        }
        "householder_product" => {
            require_args(arrays, 2, name)?;
            let output =
                crate::scipy::linalg::householder_product_host(&arrays[0], &arrays[1])?;
            single(output)
        }
        "eigh" => {
            require_args(arrays, 1, name)?;
            let lower = params
                .read()
                .ok()
                .and_then(|g| {
                    g.get("lower")
                        .and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied())
                })
                .unwrap_or(true);
            let outputs = crate::scipy::linalg::eigh_host(&arrays[0], lower)?;
            Ok(EvalOutput::Multiple(outputs.into_iter().map(as_value).collect()))
        }
        "schur" => {
            require_args(arrays, 1, name)?;
            let compute_vectors = params
                .read()
                .ok()
                .and_then(|g| {
                    g.get("compute_schur_vectors").and_then(|v| {
                        (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied()
                    })
                })
                .unwrap_or(true);
            let outputs = crate::scipy::linalg::schur_host(&arrays[0], compute_vectors)?;
            Ok(EvalOutput::Multiple(outputs.into_iter().map(as_value).collect()))
        }
        "svd" => {
            require_args(arrays, 1, name)?;
            let get_bool = |key: &str| -> bool {
                params
                    .read()
                    .ok()
                    .and_then(|g| {
                        g.get(key).and_then(|v| {
                            (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied()
                        })
                    })
                    .unwrap_or(true)
            };
            let full_matrices = get_bool("full_matrices");
            let compute_uv = get_bool("compute_uv");
            let outputs =
                crate::scipy::linalg::svd_host(&arrays[0], full_matrices, compute_uv)?;
            Ok(EvalOutput::Multiple(outputs.into_iter().map(as_value).collect()))
        }
        "fft" => {
            require_args(arrays, 1, name)?;
            let fft_type = params
                .read()
                .ok()
                .and_then(|g| {
                    g.get("fft_type")
                        .and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<String>().cloned())
                })
                .ok_or_else(|| provider_error("fft requires fft_type"))?;
            let fft_type = super::fft::FftType::parse(&fft_type)?;
            let fft_lengths: Vec<usize> = params
                .read()
                .ok()
                .and_then(|g| {
                    g.get("fft_length")
                        .and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<Vec<i64>>().cloned())
                })
                .unwrap_or_default()
                .into_iter()
                .map(|v| v as usize)
                .collect();
            let input = Arc::new(arrays[0].clone()) as CoreIrValue;
            let out = super::fft::fft_host_eval(&input, fft_type, &fft_lengths)?;
            let out_host = (&*out as &dyn std::any::Any)
                .downcast_ref::<HostArray>()
                .cloned()
                .ok_or_else(|| provider_error("fft host eval did not return a host array"))?;
            single(out_host)
        }
        "reduce_window_sum" | "reduce_window_max" | "reduce_window_min" => {
            require_args(arrays, 1, name)?;
            let op = match name {
                "reduce_window_sum" => BinOp::Add,
                "reduce_window_max" => BinOp::Maximum,
                _ => BinOp::Minimum,
            };
            let dimensions: Vec<usize> =
                param_ints(params, "window_dimensions")
                    .map_err(CoreIrError::Source)?
                    .ok_or_else(|| provider_error(format!("{name} requires window_dimensions")))?
                    .iter()
                    .map(|dim| to_usize(dim, "window dimension"))
                    .collect::<Result<_, _>>()?;
            let rank = dimensions.len();
            let strides = match param_ints(params, "window_strides").map_err(CoreIrError::Source)? {
                Some(strides) => strides
                    .iter()
                    .map(|stride| to_usize(stride, "window stride"))
                    .collect::<Result<Vec<_>, _>>()?,
                None => vec![1; rank],
            };
            let base_dilation =
                match param_ints(params, "base_dilation").map_err(CoreIrError::Source)? {
                    Some(values) => values
                        .iter()
                        .map(|value| to_usize(value, "base dilation"))
                        .collect::<Result<Vec<_>, _>>()?,
                    None => vec![1; rank],
                };
            let window_dilation =
                match param_ints(params, "window_dilation").map_err(CoreIrError::Source)? {
                    Some(values) => values
                        .iter()
                        .map(|value| to_usize(value, "window dilation"))
                        .collect::<Result<Vec<_>, _>>()?,
                    None => vec![1; rank],
                };
            let padding = super::lax::param_padding_config(params, "padding")
                .map_err(CoreIrError::Source)?
                .map(|config| {
                    config
                        .into_iter()
                        .map(|(low, high, kind)| {
                            (
                                low.to_string().parse::<i64>().unwrap_or(0),
                                high.to_string().parse::<i64>().unwrap_or(0),
                                kind.to_string().parse::<i64>().unwrap_or(0),
                            )
                        })
                        .collect::<Vec<(i64, i64, i64)>>()
                })
                .unwrap_or_else(|| vec![(0, 0, 0); rank]);
            let init = monoid_identity(arrays[0].dtype(), op)?;
            let outputs = host_reduce_window(
                arrays,
                &[init],
                WindowReducer::Monoid(op),
                &dimensions,
                &strides,
                &base_dilation,
                &window_dilation,
                &padding,
            )?;
            let out = outputs
                .into_iter()
                .next()
                .ok_or_else(|| provider_error("windowed reduction produced no result"))?;
            single(out)
        }
        "conv_general_dilated" => {
            require_args(arrays, 2, name)?;
            let spec = |key: &str| -> Result<String, CoreIrError> {
                params
                    .read()
                    .expect("JaxprParams lock poisoned")
                    .get(key)
                    .and_then(|value| {
                        (&**value as &dyn std::any::Any)
                            .downcast_ref::<String>()
                            .cloned()
                    })
                    .ok_or_else(|| provider_error(format!("conv requires {key}")))
            };
            let lhs_spec = spec("lhs_spec")?;
            let rhs_spec = spec("rhs_spec")?;
            let out_spec = spec("out_spec")?;
            let spatial_rank = out_spec.len().saturating_sub(2);
            let ints = |key: &str, default: usize| -> Vec<usize> {
                match param_ints(params, key) {
                    Ok(Some(values)) => values
                        .iter()
                        .map(|value| to_usize(value, key).unwrap_or(default))
                        .collect(),
                    _ => vec![default; spatial_rank],
                }
            };
            let strides = ints("window_strides", 1);
            let lhs_dilation = ints("lhs_dilation", 1);
            let rhs_dilation = ints("rhs_dilation", 1);
            let padding = super::lax::param_padding_config(params, "padding")
                .map_err(CoreIrError::Source)?
                .map(|config| {
                    config
                        .into_iter()
                        .map(|(low, high, _)| {
                            (
                                low.to_string().parse::<i64>().unwrap_or(0),
                                high.to_string().parse::<i64>().unwrap_or(0),
                            )
                        })
                        .collect::<Vec<(i64, i64)>>()
                })
                .unwrap_or_else(|| vec![(0, 0); spatial_rank]);
            let feature_group_count = param_int(params, "feature_group_count")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<usize>().unwrap_or(1))
                .unwrap_or(1);
            let batch_group_count = param_int(params, "batch_group_count")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<usize>().unwrap_or(1))
                .unwrap_or(1);
            if batch_group_count != 1 {
                return Err(provider_error(
                    "conv_general_dilated with batch_group_count != 1 is not implemented by the \
                     host provider",
                ));
            }
            single(host_conv(
                &arrays[0],
                &arrays[1],
                &lhs_spec,
                &rhs_spec,
                &out_spec,
                &strides,
                &padding,
                &lhs_dilation,
                &rhs_dilation,
                feature_group_count,
            )?)
        }
        "reduce_sum" | "reduce_max" | "reduce_min" | "reduce_prod" | "reduce_and"
        | "reduce_or" | "reduce_xor" => {
            require_args(arrays, 1, name)?;
            let axes_bigint: Vec<num_bigint::BigInt> = param_ints(params, "axes")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default();
            super::lax::check_reduction_axes(
                &arrays[0]
                    .shape()
                    .iter()
                    .map(|&dim| num_bigint::BigInt::from(dim))
                    .collect::<Vec<_>>(),
                arrays[0].dtype(),
                &axes_bigint,
            )
            .map_err(CoreIrError::Source)?;
            let axes: Vec<isize> = axes_bigint
                .iter()
                .map(|axis| axis.to_string().parse::<isize>().unwrap_or(0))
                .collect();
            let computation = match name {
                "reduce_sum" => reference::ReduceComputation::Add,
                "reduce_max" => reference::ReduceComputation::Max,
                "reduce_min" => reference::ReduceComputation::Min,
                "reduce_prod" => reference::ReduceComputation::Mul,
                "reduce_and" => reference::ReduceComputation::And,
                "reduce_or" => reference::ReduceComputation::Or,
                _ => reference::ReduceComputation::Xor,
            };
            if matches!(
                computation,
                reference::ReduceComputation::And
                    | reference::ReduceComputation::Or
                    | reference::ReduceComputation::Xor
            ) {
                single(host_reduce_bitwise(&arrays[0], computation, &axes)?)
            } else {
                let init = reduce_identity_scalar(arrays[0].dtype(), computation);
                single(reference::reduce(&arrays[0], init, computation, &axes).map_err(host_error)?)
            }
        }
        "reduce" => Err(provider_error(format!(
            "{name} has no host execution path; use the native backend"
        ))),
        "psum" | "pmax" | "pmin" | "pxor" => Err(provider_error(format!(
            "{name} requires a mapped axis context/device mesh; the host-array provider cannot \
             execute collectives"
        ))),
        other => Err(provider_error(format!(
            "primitive {other} is not implemented by the host evaluation provider"
        ))),
    }
}

struct EmptyEqnContextProvider;

impl JaxprEqnContextProvider for EmptyEqnContextProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

/// Value provider for dynamic tracing over [`HostArray`], [`Array`], and
/// [`DynamicJaxprTracer`] values.
pub(crate) struct HostPartialEvalValueProvider;

impl PartialEvalValueProvider for HostPartialEvalValueProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>() {
            return Ok(tracer.aval());
        }
        if let Some(array) = val.downcast_ref::<HostArray>() {
            return Ok(AbstractValueRef::new(ShapedArray::new(
                array.shape().iter().map(|&dim| BigInt::from(dim)).collect(),
                array.dtype(),
                false,
            )));
        }
        if let Some(array) = val.downcast_ref::<Array>() {
            return Ok(AbstractValueRef::new(ShapedArray::new(
                array.shape().iter().map(|&dim| BigInt::from(dim)).collect(),
                array.dtype(),
                false,
            )));
        }
        Err(provider_error(
            "dynamic tracing received an unsupported non-array value",
        ))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<DynamicJaxprTracer>().is_some()
            || val.downcast_ref::<HostArray>().is_some()
            || val.downcast_ref::<Array>().is_some()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

/// Ambient runtime used when staging primitives into a [`DynamicJaxprTrace`].
pub(crate) struct HostPartialEvalRuntime;

impl JaxprConstructionRuntime for HostPartialEvalRuntime {
    fn enable_checks(&self) -> bool {
        false
    }
}

impl PartialEvalRuntime for HostPartialEvalRuntime {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyEqnContextProvider)
    }
}

pub(crate) fn aval_shape(aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
    let cmp = aval
        .comparison()
        .ok_or_else(|| provider_error("expected a shaped abstract value"))?;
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
    Ok(found)
}

/// Bind one lax primitive application eagerly over host arrays, or stage it
/// into the active [`DynamicJaxprTrace`] when any operand is a
/// [`DynamicJaxprTracer`].
///
/// Port-specific seam used by the `jax.numpy` and `jax.lax` layers: eager
/// concrete operands evaluate directly on [`HostArray`], while traced operands
/// dispatch through [`dynamic_default_process_primitive`].
pub fn eval_primitive_host(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if let Some(trace) = find_dynamic_trace(args)? {
        let prim = primitive
            .as_primitive()
            .ok_or_else(|| provider_error("dynamic tracing requires a concrete Primitive"))?;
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
        return Ok(match out {
            DynamicPrimitiveEvalOutput::Single(tracer) => {
                vec![Arc::new(tracer) as CoreIrValue]
            }
            DynamicPrimitiveEvalOutput::Multiple(tracers) => tracers
                .into_iter()
                .map(|tracer| Arc::new(tracer) as CoreIrValue)
                .collect(),
        });
    }
    let name = primitive.name().map_err(CoreIrError::Source)?;
    let arrays: Vec<HostArray> = args.iter().map(as_array).collect::<Result<_, _>>()?;
    let out = eval_lax_primitive(&name, &arrays, &params)?;
    Ok(match out {
        EvalOutput::Single(value) => vec![value],
        EvalOutput::Multiple(values) => values,
    })
}

fn fast_dot_general(
    lhs: &HostArray,
    rhs: &HostArray,
    dimension_numbers: &reference::DotDimensionNumbers,
) -> Option<Result<HostArray, CoreIrError>> {
    use super::super::host_array::HostStorage;
    let dtype = lhs.dtype();
    if dtype != rhs.dtype() || !matches!(dtype, DType::Float32 | DType::Float64) {
        return None;
    }
    let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) = dimension_numbers;
    if lhs_contract.len() != 1 || rhs_contract.len() != 1 || lhs_batch.len() != rhs_batch.len() {
        return None;
    }
    let b = lhs_batch.len();
    if lhs.ndim() != b + 2 || rhs.ndim() != b + 2 {
        return None;
    }
    if !(0..b).all(|i| {
        lhs_batch[i] == i && rhs_batch[i] == i && lhs.shape()[i] == rhs.shape()[i]
    }) {
        return None;
    }
    if lhs_contract[0] != b + 1 || rhs_contract[0] != b {
        return None;
    }
    let m = lhs.shape()[b];
    let k = lhs.shape()[b + 1];
    let n = rhs.shape()[b + 1];
    if rhs.shape()[b] != k {
        return None;
    }
    if b == 0 {
        return Some(lhs.matmul(rhs).map_err(host_error));
    }
    let batch_count: usize = lhs.shape()[..b].iter().product();
    let mut out_shape = lhs.shape()[..b].to_vec();
    out_shape.push(m);
    out_shape.push(n);
    let lhs_stride = m * k;
    let rhs_stride = k * n;
    let out_stride = m * n;
    let storage = match (lhs.storage(), rhs.storage()) {
        (HostStorage::F64(lv), HostStorage::F64(rv)) => {
            if batch_count == 0 || m == 0 || n == 0 {
                HostStorage::F64(Vec::new())
            } else if k == 0 {
                HostStorage::F64(vec![0.0; batch_count * out_stride])
            } else {
                let mut out = Vec::with_capacity(batch_count * out_stride);
                for batch in 0..batch_count {
                    let a = &lv[batch * lhs_stride..(batch + 1) * lhs_stride];
                    let b_mat = &rv[batch * rhs_stride..(batch + 1) * rhs_stride];
                    out.extend_from_slice(&crate::_src::linalg_adapter::matmul(a, m, k, b_mat, n));
                }
                HostStorage::F64(out)
            }
        }
        (HostStorage::F32(lv), HostStorage::F32(rv)) => {
            if batch_count == 0 || m == 0 || n == 0 {
                HostStorage::F32(Vec::new())
            } else if k == 0 {
                HostStorage::F32(vec![0.0; batch_count * out_stride])
            } else {
                let mut out = Vec::with_capacity(batch_count * out_stride);
                for batch in 0..batch_count {
                    let a = &lv[batch * lhs_stride..(batch + 1) * lhs_stride];
                    let b_mat = &rv[batch * rhs_stride..(batch + 1) * rhs_stride];
                    let ma = faer::Mat::from_fn(m, k, |r, c| a[r * k + c]);
                    let mb = faer::Mat::from_fn(k, n, |r, c| b_mat[r * n + c]);
                    let mc = &ma * &mb;
                    for r in 0..m {
                        for c in 0..n {
                            out.push(mc[(r, c)]);
                        }
                    }
                }
                HostStorage::F32(out)
            }
        }
        _ => return None,
    };
    Some(HostArray::from_storage(out_shape, storage).map_err(host_error))
}

fn host_iota(shape: &[BigInt], dtype: DType, dimension: BigInt) -> Result<HostArray, CoreIrError> {
    use super::super::host_array::HostStorage;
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
    let dim_stride = *strides.get(dimension).unwrap_or(&0);
    let dim_len = shape[dimension].max(1);
    let coord_at = |flat: usize| -> usize {
        if dim_stride == 0 {
            0
        } else {
            (flat / dim_stride) % dim_len
        }
    };
    let storage = match dtype {
        DType::Int32 => HostStorage::I32((0..size).map(|flat| coord_at(flat) as i32).collect()),
        DType::Int64 => HostStorage::I64((0..size).map(|flat| coord_at(flat) as i64).collect()),
        DType::Uint32 => HostStorage::U32((0..size).map(|flat| coord_at(flat) as u32).collect()),
        DType::Uint64 => HostStorage::U64((0..size).map(|flat| coord_at(flat) as u64).collect()),
        DType::Float32 => HostStorage::F32((0..size).map(|flat| coord_at(flat) as f32).collect()),
        DType::Float64 => HostStorage::F64((0..size).map(|flat| coord_at(flat) as f64).collect()),
        _ => {
            let values: Vec<super::super::host_array::Num> = (0..size)
                .map(|flat| super::super::host_array::Num::I(coord_at(flat) as i128))
                .collect();
            super::super::host_array::nums_to_storage(&values, dtype)
        }
    };
    HostArray::from_storage(shape, storage).map_err(host_error)
}

fn host_select(which: &HostArray, cases: &[HostArray]) -> Result<HostArray, CoreIrError> {
    if cases.is_empty() {
        return Err(provider_error("select requires at least one case"));
    }
    let bool_predicate = which.dtype() == DType::Bool;
    if bool_predicate {
        if cases.len() > 2 {
            return Err(provider_error(
                "select with boolean `which` cannot have > 2 cases.",
            ));
        }
        if cases.len() == 2 {
            return HostArray::where_select(which, &cases[1], &cases[0]).map_err(host_error);
        }
        return Ok(cases[0].clone());
    }
    let predicate = which.cast(DType::Int64).map_err(host_error)?;
    let last = cases.len() - 1;
    let mut result = cases[last].clone();
    for (index, case) in cases.iter().enumerate().take(last) {
        let cmp = if index == 0 {
            BinOp::LessEqual
        } else {
            BinOp::Equal
        };
        let selected = predicate
            .binary(
                &HostArray::scalar(HostScalar::I64(index as i64)).map_err(host_error)?,
                cmp,
            )
            .map_err(host_error)?;
        result = HostArray::where_select(&selected, case, &result).map_err(host_error)?;
    }
    Ok(result)
}

/// Shape of a host-array or traced value (binding helper for the public `lax` API).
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
pub fn value_as_host_array(value: &CoreIrValue) -> Result<HostArray, CoreIrError> {
    as_array(value)
}

/// Host implementation of `lax.sort`: lexicographic ordering on the first
/// `num_keys` operands, applied per lane along `axis`.
fn host_sort(
    arrays: &[HostArray],
    axis: usize,
    num_keys: usize,
) -> Result<Vec<HostArray>, CoreIrError> {
    let shape = arrays[0].shape().to_vec();
    let rank = shape.len();
    let axis_len = shape[axis];
    let size: usize = shape.iter().product();
    let rest = size.checked_div(axis_len).unwrap_or(0);

    if rest == 0 {
        // Nothing to sort (an empty lane); return the inputs unchanged.
        return Ok(arrays.to_vec());
    }
    let mut order: Vec<usize> = vec![axis];
    order.extend((0..rank).filter(|&dim| dim != axis));
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in order.iter().enumerate() {
        inverse[dim] = position;
    }

    let fronts: Vec<HostArray> = arrays
        .iter()
        .map(|array| {
            array
                .transpose(Some(&order))
                .and_then(|transposed| transposed.reshape(&[axis_len as isize, rest as isize]))
                .map_err(host_error)
        })
        .collect::<Result<_, _>>()?;
    let values: Vec<Vec<crate::_src::host_array::Num>> = fronts
        .iter()
        .map(|front| crate::_src::host_array::storage_to_nums(front.storage()))
        .collect();

    let mut lane_indices: Vec<Vec<i64>> = Vec::with_capacity(rest);
    for lane in 0..rest {
        let mut indices: Vec<usize> = (0..axis_len).collect();
        indices.sort_by(|&left, &right| {
            for key_values in values.iter().take(num_keys) {
                let ordering = super::super::host_array::num_compare(
                    key_values[left * rest + lane],
                    key_values[right * rest + lane],
                );
                if ordering != std::cmp::Ordering::Equal {
                    return ordering;
                }
            }
            std::cmp::Ordering::Equal
        });
        lane_indices.push(indices.into_iter().map(|index| index as i64).collect());
    }

    let mut restored = Vec::with_capacity(fronts.len());
    let mut restored_shape = vec![axis_len];
    restored_shape.extend(
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| *dim != axis)
            .map(|(_, &dim)| dim),
    );
    for front in fronts {
        let mut columns = Vec::with_capacity(rest);
        for (lane, indices) in lane_indices.iter().enumerate() {
            let column = front.take(&[lane as i64], 1).map_err(host_error)?;
            columns.push(column.take(indices, 0).map_err(host_error)?);
        }
        let sorted = HostArray::concatenate(&columns, 1).map_err(host_error)?;
        let dims: Vec<isize> = restored_shape.iter().map(|&dim| dim as isize).collect();
        restored.push(
            sorted
                .reshape(&dims)
                .and_then(|reshaped| reshaped.transpose(Some(&inverse)))
                .map_err(host_error)?,
        );
    }
    Ok(restored)
}

/// Host `lax.gather` (empty operand/start batching dims).
fn host_gather(
    operand: &HostArray,
    indices: &HostArray,
    numbers: &super::lax::GatherDimensionNumbers,
    slice_sizes: &[usize],
    mode: &str,
    fill_value: Option<&HostArray>,
) -> Result<HostArray, CoreIrError> {
    if !numbers.operand_batching_dims.is_empty() {
        return Err(provider_error(
            "gather with operand_batching_dims is not implemented by the host provider",
        ));
    }
    if !matches!(mode, "promise_in_bounds" | "clip" | "fill") {
        return Err(provider_error(format!(
            "gather mode {mode:?} is not implemented by the host provider"
        )));
    }
    let operand_shape = operand.shape().to_vec();
    let operand_rank = operand_shape.len();
    let index_shape = indices.shape().to_vec();
    if index_shape.is_empty() {
        return Err(provider_error("gather indices must have rank >= 1"));
    }
    let index_vector_dim = index_shape.len() - 1;
    let k = index_shape[index_vector_dim];
    if k != numbers.start_index_map.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Gather op start_index_map length must match the index vector dimension",
        )));
    }
    if slice_sizes.len() != operand_rank {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Gather op must have one slice size for every input dimension",
        )));
    }
    if numbers
        .start_index_map
        .iter()
        .any(|&dim| dim >= operand_rank)
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Invalid start_index_map entry",
        )));
    }
    for &dim in &numbers.collapsed_slice_dims {
        if dim >= operand_rank || slice_sizes[dim] != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "Gather op can only collapse slice dims with bound 1",
            )));
        }
    }
    let index_space = &index_shape[..index_vector_dim];
    let index_count: usize = index_space.iter().product();
    let index_space_strides = super::super::host_array::row_major_strides(index_space);
    let operand_strides = super::super::host_array::row_major_strides(&operand_shape);

    // Output shape and the offset mapping, mirroring `_gather_shape_computation`.
    let output_rank = numbers.offset_dims.len() + index_space.len();
    let mut output_shape = Vec::with_capacity(output_rank);
    // For each output position: `Some(offset_index)` for an offset dim, else the
    // index-space position it consumes.
    let mut offset_positions: Vec<(usize, usize)> = Vec::new();
    let mut index_positions: Vec<(usize, usize)> = Vec::new();
    let batching = &numbers.operand_batching_dims;
    let offset_operand_dims: Vec<usize> = (0..operand_rank)
        .filter(|dim| !numbers.collapsed_slice_dims.contains(dim) && !batching.contains(dim))
        .collect();
    let mut next_index_dim = 0usize;
    let mut next_offset = 0usize;
    for position in 0..output_rank {
        if numbers.offset_dims.contains(&position) {
            let operand_dim = *offset_operand_dims.get(next_offset).ok_or_else(|| {
                provider_error("gather offset_dims exceed the sliced operand rank")
            })?;
            output_shape.push(slice_sizes[operand_dim]);
            offset_positions.push((position, next_offset));
            next_offset += 1;
        } else {
            output_shape.push(index_space[next_index_dim]);
            index_positions.push((position, next_index_dim));
            next_index_dim += 1;
        }
    }
    let output_strides = super::super::host_array::row_major_strides(&output_shape);
    let output_size: usize = output_shape.iter().product();

    let operand_values = super::super::host_array::storage_to_nums(operand.storage());
    let index_values: Vec<i128> = super::super::host_array::storage_to_nums(indices.storage())
        .into_iter()
        .map(super::super::host_array::num_to_i128)
        .collect();
    let fill_num = fill_value
        .and_then(|array| {
            super::super::host_array::storage_to_nums(array.storage())
                .first()
                .copied()
        })
        .or_else(|| match operand.dtype() {
            DType::Bool => Some(super::super::host_array::Num::I(0)),
            DType::Float32 | DType::Float64 => Some(super::super::host_array::Num::F(0.0)),
            DType::Complex64 | DType::Complex128 => {
                Some(super::super::host_array::Num::C(0.0, 0.0))
            }
            DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => {
                Some(super::super::host_array::Num::U(0))
            }
            _ => Some(super::super::host_array::Num::I(0)),
        });

    // Slice extents in output order.
    let slice_extents: Vec<usize> = offset_operand_dims
        .iter()
        .map(|&dim| slice_sizes[dim])
        .collect();
    let slice_strides = super::super::host_array::row_major_strides(&slice_extents);
    let slice_size: usize = slice_extents.iter().product();

    let mut output = vec![fill_num.expect("fill default"); output_size];
    let mut index_coords = vec![0usize; index_space.len()];
    let mut offset_coords = vec![0usize; slice_extents.len()];
    let mut base = vec![0i128; operand_rank];
    for index_flat in 0..index_count {
        let mut remainder = index_flat;
        for dim in 0..index_space.len() {
            let stride = index_space_strides[dim];
            index_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
            remainder %= stride.max(1);
        }
        base.fill(0);
        let mut skip = false;
        for (position, &operand_dim) in numbers.start_index_map.iter().enumerate() {
            let value = index_values[index_flat * k + position];
            let limit = operand_shape[operand_dim] as i128;
            let slice = slice_sizes[operand_dim] as i128;
            let value = match mode {
                "clip" => value.clamp(0, (limit - slice).max(0)),
                _ => value,
            };
            if mode != "promise_in_bounds" && (value < 0 || value + slice > limit) {
                if mode == "fill" {
                    skip = true;
                    break;
                }
                return Err(provider_error(format!(
                    "gather index {value} is out of bounds for operand dimension {operand_dim}"
                )));
            }
            if value < 0 || value + slice > limit {
                return Err(provider_error(format!(
                    "gather index {value} is out of bounds for operand dimension {operand_dim}                      (promise_in_bounds)"
                )));
            }
            base[operand_dim] = value;
        }
        if skip {
            continue;
        }
        // Every start index contributes its base coordinate, including
        // collapsed dims (which take no offset).
        let mut base_operand_flat = 0usize;
        for (operand_dim, &coordinate) in base.iter().enumerate() {
            base_operand_flat += coordinate as usize * operand_strides[operand_dim];
        }
        let mut base_output_flat = 0usize;
        for &(position, index_dim) in &index_positions {
            base_output_flat += index_coords[index_dim] * output_strides[position];
        }
        for slice_flat in 0..slice_size {
            let mut remainder = slice_flat;
            for dim in 0..slice_extents.len() {
                let stride = slice_strides[dim];
                offset_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                remainder %= stride.max(1);
            }
            let mut operand_flat = base_operand_flat;
            for (offset_index, &operand_dim) in offset_operand_dims.iter().enumerate() {
                operand_flat += offset_coords[offset_index] * operand_strides[operand_dim];
            }
            let mut output_flat = base_output_flat;
            for &(position, offset_index) in &offset_positions {
                output_flat += offset_coords[offset_index] * output_strides[position];
            }
            output[output_flat] = operand_values[operand_flat];
        }
    }

    HostArray::from_storage(
        output_shape,
        super::super::host_array::nums_to_storage(&output, operand.dtype()),
    )
    .map_err(host_error)
}

fn num_add(
    left: super::super::host_array::Num,
    right: super::super::host_array::Num,
) -> super::super::host_array::Num {
    use super::super::host_array::Num;
    match (left, right) {
        (Num::F(a), Num::F(b)) => Num::F(a + b),
        (Num::C(ar, ai), Num::C(br, bi)) => Num::C(ar + br, ai + bi),
        (Num::U(a), Num::U(b)) => Num::U(a.wrapping_add(b)),
        (Num::U(a), Num::I(b)) => Num::I((a as i128).wrapping_add(b)),
        (Num::I(a), Num::U(b)) => Num::I(a.wrapping_add(b as i128)),
        (Num::I(a), Num::I(b)) => Num::I(a.wrapping_add(b)),
        (a, b) => Num::F(
            super::super::host_array::num_to_f64(a) + super::super::host_array::num_to_f64(b),
        ),
    }
}

fn num_mul(
    left: super::super::host_array::Num,
    right: super::super::host_array::Num,
) -> super::super::host_array::Num {
    use super::super::host_array::Num;
    match (left, right) {
        (Num::F(a), Num::F(b)) => Num::F(a * b),
        (Num::C(ar, ai), Num::C(br, bi)) => Num::C(ar * br - ai * bi, ar * bi + ai * br),
        (Num::U(a), Num::U(b)) => Num::U(a.wrapping_mul(b)),
        (Num::U(a), Num::I(b)) => Num::I((a as i128).wrapping_mul(b)),
        (Num::I(a), Num::U(b)) => Num::I(a.wrapping_mul(b as i128)),
        (Num::I(a), Num::I(b)) => Num::I(a.wrapping_mul(b)),
        (a, b) => Num::F(
            super::super::host_array::num_to_f64(a) * super::super::host_array::num_to_f64(b),
        ),
    }
}

/// Host `lax.scatter*` for update/add/mul with empty batching dims.
fn host_scatter(
    operand: &HostArray,
    indices: &HostArray,
    updates: &HostArray,
    numbers: &super::lax::ScatterDimensionNumbers,
    combine: &str,
    mode: &str,
) -> Result<HostArray, CoreIrError> {
    use super::super::host_array::{num_to_i128, nums_to_storage, storage_to_nums};
    if !numbers.operand_batching_dims.is_empty() {
        return Err(provider_error(
            "scatter with operand_batching_dims is not implemented by the host provider",
        ));
    }
    if !matches!(mode, "promise_in_bounds" | "clip" | "fill" | "drop") {
        return Err(provider_error(format!(
            "scatter mode {mode:?} is not implemented by the host provider"
        )));
    }
    if !matches!(combine, "update" | "add" | "mul") {
        return Err(provider_error(format!(
            "scatter combine {combine:?} is not implemented by the host provider"
        )));
    }
    let operand_shape = operand.shape().to_vec();
    let operand_rank = operand_shape.len();
    let index_shape = indices.shape().to_vec();
    if index_shape.is_empty() {
        return Err(provider_error("scatter indices must have rank >= 1"));
    }
    let index_vector_dim = index_shape.len() - 1;
    let k = index_shape[index_vector_dim];
    if k != numbers.scatter_dims_to_operand_dims.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "scatter scatter_dims_to_operand_dims length must match the index vector",
        )));
    }
    let index_space = &index_shape[..index_vector_dim];
    let index_count: usize = index_space.iter().product();
    let index_space_strides = super::super::host_array::row_major_strides(index_space);

    let window_operand_dims: Vec<usize> = (0..operand_rank)
        .filter(|dim| !numbers.inserted_window_dims.contains(dim))
        .collect();
    let window_extents: Vec<usize> = window_operand_dims
        .iter()
        .map(|&dim| operand_shape[dim])
        .collect();
    let window_rank = window_extents.len();
    let updates_shape = updates.shape().to_vec();
    if updates_shape.len() != index_space.len() + window_rank {
        return Err(provider_error(
            "scatter updates rank must equal the index space rank plus the window rank",
        ));
    }
    // Decode the updates layout: window dims hold window coordinates, the rest
    // hold index-space coordinates in order.
    let mut updates_is_window = vec![false; updates_shape.len()];
    for &position in &numbers.update_window_dims {
        if position >= updates_shape.len() {
            return Err(provider_error("scatter update_window_dims out of range"));
        }
        updates_is_window[position] = true;
    }
    let mut index_positions = Vec::new();
    let mut window_positions = Vec::new();
    let mut next_index = 0usize;
    let mut next_window = 0usize;
    for (position, &is_window) in updates_is_window.iter().enumerate() {
        if is_window {
            if next_window >= window_rank {
                return Err(provider_error("scatter has too many update window dims"));
            }
            if updates_shape[position] != window_extents[next_window] {
                return Err(provider_error(
                    "scatter window dimension size must match the operand dimension",
                ));
            }
            window_positions.push(position);
            next_window += 1;
        } else {
            if next_index >= index_space.len() || updates_shape[position] != index_space[next_index]
            {
                return Err(provider_error(
                    "scatter non-window update dims must match the index space",
                ));
            }
            index_positions.push(position);
            next_index += 1;
        }
    }
    let updates_strides = super::super::host_array::row_major_strides(&updates_shape);
    let operand_strides = super::super::host_array::row_major_strides(&operand_shape);
    let window_strides = super::super::host_array::row_major_strides(&window_extents);
    let window_size: usize = window_extents.iter().product();
    let operand_values = storage_to_nums(operand.storage());
    let index_values: Vec<i128> = storage_to_nums(indices.storage())
        .into_iter()
        .map(num_to_i128)
        .collect();
    let update_values = storage_to_nums(updates.storage());
    let mut output = operand_values;
    let mut is_window_operand = vec![false; operand_rank];
    for &operand_dim in &window_operand_dims {
        is_window_operand[operand_dim] = true;
    }
    let mut index_coords = vec![0usize; index_space.len()];
    let mut window_coords = vec![0usize; window_rank];
    let mut base = vec![0i128; operand_rank];

    for index_flat in 0..index_count {
        let mut remainder = index_flat;
        for dim in 0..index_space.len() {
            let stride = index_space_strides[dim];
            index_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
            remainder %= stride.max(1);
        }
        base.fill(0);
        let mut skip = false;
        for (position, &operand_dim) in numbers.scatter_dims_to_operand_dims.iter().enumerate() {
            if operand_dim >= operand_rank {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "Invalid scatter_dims_to_operand_dims entry",
                )));
            }
            let value = index_values[index_flat * k + position];
            let inserted = numbers.inserted_window_dims.contains(&operand_dim);
            let extent = if inserted {
                1
            } else {
                operand_shape[operand_dim]
            };
            let limit = operand_shape[operand_dim] as i128;
            let value = match mode {
                "clip" => value.clamp(0, (limit - extent as i128).max(0)),
                "fill" | "drop" => value,
                _ => value,
            };
            if value < 0 || value + extent as i128 > limit {
                match mode {
                    "fill" | "drop" => {
                        skip = true;
                        break;
                    }
                    "clip" => {}
                    _ => {
                        return Err(provider_error(format!(
                            "scatter index {value} is out of bounds for operand dimension \
                             {operand_dim}"
                        )));
                    }
                }
            }
            if value < 0 || value + extent as i128 > limit {
                return Err(provider_error(format!(
                    "scatter index {value} is out of bounds for operand dimension {operand_dim}"
                )));
            }
            base[operand_dim] = value;
        }
        if skip {
            continue;
        }
        let mut base_operand_flat = 0usize;
        for (operand_dim, &start) in base.iter().enumerate() {
            if !is_window_operand[operand_dim] {
                base_operand_flat += start as usize * operand_strides[operand_dim];
            }
        }
        let mut base_updates_flat = 0usize;
        for (index_dim, &updates_dim) in index_positions.iter().enumerate() {
            base_updates_flat += index_coords[index_dim] * updates_strides[updates_dim];
        }
        for window_flat in 0..window_size {
            let mut remainder = window_flat;
            for dim in 0..window_rank {
                let stride = window_strides[dim];
                window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                remainder %= stride.max(1);
            }
            let mut operand_flat = base_operand_flat;
            for (window_index, &operand_dim) in window_operand_dims.iter().enumerate() {
                operand_flat += window_coords[window_index] * operand_strides[operand_dim];
            }
            let mut updates_flat = base_updates_flat;
            for (window_dim, &updates_dim) in window_positions.iter().enumerate() {
                updates_flat += window_coords[window_dim] * updates_strides[updates_dim];
            }
            let update = update_values[updates_flat];
            output[operand_flat] = match combine {
                "add" => num_add(output[operand_flat], update),
                "mul" => num_mul(output[operand_flat], update),
                _ => update,
            };
        }
    }

    HostArray::from_storage(operand_shape, nums_to_storage(&output, operand.dtype()))
        .map_err(host_error)
}

/// Evaluate a closed jaxpr over host arrays with the host provider.
fn eval_host_jaxpr(
    jaxpr: &super::super::core::Jaxpr,
    values: &[HostArray],
) -> Result<Vec<HostArray>, CoreIrError> {
    let consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    let args: Vec<CoreIrValue> = values
        .iter()
        .cloned()
        .map(|array| Arc::new(array) as CoreIrValue)
        .collect();
    let mut provider = HostArrayEvalProvider;
    let outs = super::super::core::eval_jaxpr(jaxpr, &consts, &args, false, &mut provider)
        .map_err(|error| match error {
            super::super::core::JaxprError::Core(error) => error,
            other => provider_error(other.to_string()),
        })?;
    outs.into_iter()
        .map(|value| {
            (&*value as &dyn std::any::Any)
                .downcast_ref::<HostArray>()
                .cloned()
                .ok_or_else(|| provider_error("control-flow jaxpr returned a non-host array"))
        })
        .collect()
}

/// Monoid identity scalar for `lax.reduce_window_sum/max/min` (`lax._zero`,
/// `lax._get_max_identity`, `lax._get_min_identity`).
fn monoid_identity(dtype: DType, op: BinOp) -> Result<HostArray, CoreIrError> {
    use super::super::host_array::{nums_to_storage, Num};
    let integer = matches!(
        dtype,
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
    );
    let unsigned = matches!(
        dtype,
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64
    );
    let complex = matches!(dtype, DType::Complex64 | DType::Complex128);
    let value = match op {
        BinOp::Add => {
            if complex {
                Num::C(0.0, 0.0)
            } else if unsigned {
                Num::U(0)
            } else if integer {
                Num::I(0)
            } else {
                Num::F(0.0)
            }
        }
        BinOp::Maximum => {
            if unsigned {
                Num::U(0)
            } else if integer {
                Num::I(i64::MIN as i128)
            } else {
                Num::F(f64::NEG_INFINITY)
            }
        }
        BinOp::Minimum => {
            if unsigned {
                Num::U(u128::from(u64::MAX))
            } else if integer {
                Num::I(i64::MAX as i128)
            } else {
                Num::F(f64::INFINITY)
            }
        }
        other => {
            return Err(provider_error(format!(
                "windowed reduction has no identity for {}",
                other.name()
            )))
        }
    };
    HostArray::from_storage(Vec::new(), nums_to_storage(&[value], dtype)).map_err(host_error)
}

/// Reducer used by the host windowed reduction.
enum WindowReducer<'a> {
    /// Fold the reducer jaxpr over each window (`lax.reduce_window`).
    Jaxpr(&'a super::super::core::Jaxpr),
    /// Fold a monoid primitive (`add`/`max`/`min`) over each window.
    Monoid(BinOp),
}

/// Identity scalar for the fixed reduction primitives (`lax._zero`,
/// `lax._get_max_identity`, `lax._get_min_identity`, `lax._one`).
fn host_reduce_bitwise(
    operand: &HostArray,
    computation: reference::ReduceComputation,
    axes: &[isize],
) -> Result<HostArray, CoreIrError> {
    use crate::_src::host_array::{HostStorage, row_major_strides};
    let in_shape = operand.shape();
    let rank = in_shape.len();
    let mut reduced = vec![false; rank];
    for &axis in axes {
        let idx = if axis < 0 {
            axis + rank as isize
        } else {
            axis
        };
        if idx < 0 || idx as usize >= rank {
            return Err(invalid_parameter(format!(
                "reduction axis {axis} is out of bounds for rank {rank}"
            )));
        }
        reduced[idx as usize] = true;
    }
    let out_shape: Vec<usize> = in_shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (!reduced[i]).then_some(d))
        .collect();
    let out_size: usize = out_shape.iter().product();
    let out_strides = row_major_strides(&out_shape);
    let in_strides = row_major_strides(in_shape);
    let out_index_of = |in_flat: usize| -> usize {
        let mut rem = in_flat;
        let mut out_flat = 0usize;
        let mut out_dim = 0usize;
        for d in 0..rank {
            let coord = if in_strides[d] == 0 {
                0
            } else {
                rem / in_strides[d]
            };
            rem -= coord * in_strides[d];
            if !reduced[d] {
                out_flat += coord * out_strides[out_dim];
                out_dim += 1;
            }
        }
        out_flat
    };
    let in_size = operand.size();
    let op = computation;
    macro_rules! fold_bits {
        ($vals:expr, $init:expr, $variant:path) => {{
            let mut acc = vec![$init; out_size];
            for in_flat in 0..in_size {
                let dst = out_index_of(in_flat);
                let v = $vals[in_flat];
                acc[dst] = match op {
                    reference::ReduceComputation::And => acc[dst] & v,
                    reference::ReduceComputation::Or => acc[dst] | v,
                    _ => acc[dst] ^ v,
                };
            }
            $variant(acc)
        }};
    }
    let storage = match operand.storage() {
        HostStorage::Bool(vs) => fold_bits!(vs, matches!(op, reference::ReduceComputation::And), HostStorage::Bool),
        HostStorage::I8(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, HostStorage::I8),
        HostStorage::I16(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, HostStorage::I16),
        HostStorage::I32(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, HostStorage::I32),
        HostStorage::I64(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, HostStorage::I64),
        HostStorage::U8(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u8::MAX } else { 0 }, HostStorage::U8),
        HostStorage::U16(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u16::MAX } else { 0 }, HostStorage::U16),
        HostStorage::U32(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u32::MAX } else { 0 }, HostStorage::U32),
        HostStorage::U64(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u64::MAX } else { 0 }, HostStorage::U64),
        other => {
            return Err(provider_error(format!(
                "bitwise reduction does not support dtype {:?}",
                other.dtype()
            )));
        }
    };
    HostArray::from_storage(out_shape, storage).map_err(host_error)
}

fn reduce_identity_scalar(
    dtype: DType,
    computation: reference::ReduceComputation,
) -> HostScalar {
    use reference::ReduceComputation as Op;
    let integer = matches!(
        dtype,
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
    );
    let unsigned = matches!(
        dtype,
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64
    );
    let boolean = dtype == DType::Bool;
    match computation {
        Op::Add => {
            if unsigned {
                HostScalar::U64(0)
            } else if boolean {
                HostScalar::Bool(false)
            } else if integer {
                HostScalar::I64(0)
            } else {
                HostScalar::F64(0.0)
            }
        }
        Op::Mul => {
            if unsigned {
                HostScalar::U64(1)
            } else if boolean {
                HostScalar::Bool(true)
            } else if integer {
                HostScalar::I64(1)
            } else {
                HostScalar::F64(1.0)
            }
        }
        Op::Max => match dtype {
            DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => HostScalar::U64(0),
            DType::Int8 => HostScalar::I64(i8::MIN as i64),
            DType::Int16 => HostScalar::I64(i16::MIN as i64),
            DType::Int32 => HostScalar::I64(i32::MIN as i64),
            DType::Int64 => HostScalar::I64(i64::MIN),
            DType::Bool => HostScalar::Bool(false),
            _ => HostScalar::F64(f64::NEG_INFINITY),
        },
        Op::Min => match dtype {
            DType::Uint8 => HostScalar::U64(u8::MAX as u64),
            DType::Uint16 => HostScalar::U64(u16::MAX as u64),
            DType::Uint32 => HostScalar::U64(u32::MAX as u64),
            DType::Uint64 => HostScalar::U64(u64::MAX),
            DType::Int8 => HostScalar::I64(i8::MAX as i64),
            DType::Int16 => HostScalar::I64(i16::MAX as i64),
            DType::Int32 => HostScalar::I64(i32::MAX as i64),
            DType::Int64 => HostScalar::I64(i64::MAX),
            DType::Bool => HostScalar::Bool(true),
            _ => HostScalar::F64(f64::INFINITY),
        },
        Op::And => match dtype {
            DType::Uint8 => HostScalar::U64(u8::MAX as u64),
            DType::Uint16 => HostScalar::U64(u16::MAX as u64),
            DType::Uint32 => HostScalar::U64(u32::MAX as u64),
            DType::Uint64 => HostScalar::U64(u64::MAX),
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => HostScalar::I64(-1),
            _ => HostScalar::Bool(true),
        },
        Op::Or | Op::Xor => {
            if unsigned {
                HostScalar::U64(0)
            } else if integer {
                HostScalar::I64(0)
            } else {
                HostScalar::Bool(false)
            }
        }
    }
}

/// Host `lax.reduce_window`: fold the reducer over each window.
#[allow(clippy::too_many_arguments)]
fn host_reduce_window(
    operands: &[HostArray],
    inits: &[HostArray],
    reducer: WindowReducer<'_>,
    dimensions: &[usize],
    strides: &[usize],
    base_dilation: &[usize],
    window_dilation: &[usize],
    padding: &[(i64, i64, i64)],
) -> Result<Vec<HostArray>, CoreIrError> {
    use super::super::host_array::{nums_to_storage, storage_to_nums};
    let operand_shape = operands[0].shape().to_vec();
    let rank = operand_shape.len();
    if dimensions.len() != rank
        || strides.len() != rank
        || base_dilation.len() != rank
        || window_dilation.len() != rank
        || padding.len() != rank
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "reduce_window parameter lengths must match the operand rank",
        )));
    }
    let mut padded_sizes = Vec::with_capacity(rank);
    let mut output_shape = Vec::with_capacity(rank);
    let mut pads = Vec::with_capacity(rank);
    for dim in 0..rank {
        let size = operand_shape[dim] as i64;
        let window = (dimensions[dim] as i64 - 1) * window_dilation[dim] as i64 + 1;
        let (low, high) = if padding[dim].2 == 1 {
            // `SAME` padding: distribute the total padding, larger half last.
            let out = (size + strides[dim] as i64 - 1) / strides[dim] as i64;
            let total = ((out - 1) * strides[dim] as i64 + window - size).max(0);
            (total / 2, total - total / 2)
        } else {
            (padding[dim].0, padding[dim].1)
        };
        pads.push((low, high));
        let dilated_operand = (size - 1) * base_dilation[dim] as i64 + 1;
        let padded = dilated_operand + low + high;
        if padded < window {
            output_shape.push(0usize);
        } else {
            output_shape.push(((padded - window) / strides[dim] as i64 + 1) as usize);
        }
        // `effective` below is measured in the *dilated operand* frame, so the
        // bound excludes the padding that was subtracted off.
        padded_sizes.push(dilated_operand.max(0) as usize);
    }
    let output_size: usize = output_shape.iter().product();
    let output_strides = super::super::host_array::row_major_strides(&output_shape);
    let operand_strides = super::super::host_array::row_major_strides(&operand_shape);
    let window_strides_flat = super::super::host_array::row_major_strides(dimensions);
    let window_size: usize = dimensions.iter().product();
    if inits.len() != operands.len() {
        return Err(provider_error(
            "reduce_window requires one init_value per operand",
        ));
    }
    let mut output_coords = vec![0usize; rank];
    let mut window_coords = vec![0usize; rank];

    // Fast path for single-operand monoid reductions: avoid boxing every window
    // element into a HostArray and dispatching HostArray::binary in the inner loop.
    if let WindowReducer::Monoid(op) = &reducer
        && operands.len() == 1
    {
        use super::super::host_array::HostStorage;
        let storage = match (operands[0].storage(), inits[0].storage(), *op) {
            (
                HostStorage::F32(src),
                HostStorage::F32(init_slice),
                BinOp::Add | BinOp::Maximum | BinOp::Minimum,
            ) if inits[0].shape().is_empty() && init_slice.len() == 1 => {
                let init_val = init_slice[0];
                let mut out = Vec::with_capacity(output_size);
                for output_flat in 0..output_size {
                    let mut remainder = output_flat;
                    for dim in 0..rank {
                        let stride = output_strides[dim];
                        output_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                        remainder %= stride.max(1);
                    }
                    let mut acc = init_val;
                    for window_flat in 0..window_size {
                        let mut remainder = window_flat;
                        for dim in 0..rank {
                            let stride = window_strides_flat[dim];
                            window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                            remainder %= stride.max(1);
                        }
                        let mut element_flat = 0usize;
                        let mut inside = true;
                        for dim in 0..rank {
                            let effective = output_coords[dim] as i64 * strides[dim] as i64
                                - pads[dim].0
                                + window_coords[dim] as i64 * window_dilation[dim] as i64;
                            let base = base_dilation[dim] as i64;
                            if effective < 0
                                || effective >= padded_sizes[dim] as i64
                                || effective % base != 0
                            {
                                inside = false;
                                break;
                            }
                            element_flat += (effective / base) as usize * operand_strides[dim];
                        }
                        let val = if inside { src[element_flat] } else { init_val };
                        acc = match *op {
                            BinOp::Add => acc + val,
                            BinOp::Maximum => {
                                if acc.is_nan() || val.is_nan() {
                                    f32::NAN
                                } else {
                                    acc.max(val)
                                }
                            }
                            _ => {
                                if acc.is_nan() || val.is_nan() {
                                    f32::NAN
                                } else {
                                    acc.min(val)
                                }
                            }
                        };
                    }
                    out.push(acc);
                }
                Some(HostStorage::F32(out))
            }
            (
                HostStorage::F64(src),
                HostStorage::F64(init_slice),
                BinOp::Add | BinOp::Maximum | BinOp::Minimum,
            ) if inits[0].shape().is_empty() && init_slice.len() == 1 => {
                let init_val = init_slice[0];
                let mut out = Vec::with_capacity(output_size);
                for output_flat in 0..output_size {
                    let mut remainder = output_flat;
                    for dim in 0..rank {
                        let stride = output_strides[dim];
                        output_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                        remainder %= stride.max(1);
                    }
                    let mut acc = init_val;
                    for window_flat in 0..window_size {
                        let mut remainder = window_flat;
                        for dim in 0..rank {
                            let stride = window_strides_flat[dim];
                            window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                            remainder %= stride.max(1);
                        }
                        let mut element_flat = 0usize;
                        let mut inside = true;
                        for dim in 0..rank {
                            let effective = output_coords[dim] as i64 * strides[dim] as i64
                                - pads[dim].0
                                + window_coords[dim] as i64 * window_dilation[dim] as i64;
                            let base = base_dilation[dim] as i64;
                            if effective < 0
                                || effective >= padded_sizes[dim] as i64
                                || effective % base != 0
                            {
                                inside = false;
                                break;
                            }
                            element_flat += (effective / base) as usize * operand_strides[dim];
                        }
                        let val = if inside { src[element_flat] } else { init_val };
                        acc = match *op {
                            BinOp::Add => acc + val,
                            BinOp::Maximum => {
                                if acc.is_nan() || val.is_nan() {
                                    f64::NAN
                                } else {
                                    acc.max(val)
                                }
                            }
                            _ => {
                                if acc.is_nan() || val.is_nan() {
                                    f64::NAN
                                } else {
                                    acc.min(val)
                                }
                            }
                        };
                    }
                    out.push(acc);
                }
                Some(HostStorage::F64(out))
            }
            _ => None,
        };
        if let Some(storage) = storage {
            return Ok(vec![
                HostArray::from_storage(output_shape, storage).map_err(host_error)?,
            ]);
        }
    }

    let operand_values: Vec<Vec<super::super::host_array::Num>> = operands
        .iter()
        .map(|operand| storage_to_nums(operand.storage()))
        .collect();
    let init_values: Vec<super::super::host_array::Num> = inits
        .iter()
        .map(|init| {
            storage_to_nums(init.storage())
                .first()
                .copied()
                .ok_or_else(|| provider_error("reduce_window init_values must be scalars"))
        })
        .collect::<Result<_, _>>()?;

    let mut result: Vec<Vec<super::super::host_array::Num>> = operands
        .iter()
        .map(|_| Vec::with_capacity(output_size))
        .collect();
    for output_flat in 0..output_size {
        let mut remainder = output_flat;
        for dim in 0..rank {
            let stride = output_strides[dim];
            output_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
            remainder %= stride.max(1);
        }
        let mut accumulators: Vec<HostArray> = inits.to_vec();
        for window_flat in 0..window_size {
            let mut remainder = window_flat;
            for dim in 0..rank {
                let stride = window_strides_flat[dim];
                window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                remainder %= stride.max(1);
            }
            let mut element_flat = 0usize;
            let mut inside = true;
            for dim in 0..rank {
                let effective = output_coords[dim] as i64 * strides[dim] as i64 - pads[dim].0
                    + window_coords[dim] as i64 * window_dilation[dim] as i64;
                let base = base_dilation[dim] as i64;
                if effective < 0 || effective >= padded_sizes[dim] as i64 || effective % base != 0 {
                    inside = false;
                    break;
                }
                element_flat += (effective / base) as usize * operand_strides[dim];
            }
            let mut args: Vec<HostArray> = accumulators.clone();
            for (operand_index, operand) in operands.iter().enumerate() {
                let value = if inside {
                    operand_values[operand_index][element_flat]
                } else {
                    init_values[operand_index]
                };
                let scalar =
                    HostArray::from_storage(Vec::new(), nums_to_storage(&[value], operand.dtype()))
                        .map_err(host_error)?;
                args.push(scalar);
            }
            accumulators = match &reducer {
                WindowReducer::Jaxpr(jaxpr) => eval_host_jaxpr(jaxpr, &args)?,
                WindowReducer::Monoid(op) => args[accumulators.len()..]
                    .iter()
                    .zip(accumulators.iter())
                    .map(|(update, accumulator)| {
                        accumulator.binary(update, *op).map_err(host_error)
                    })
                    .collect::<Result<_, _>>()?,
            };
        }
        for (operand_index, accumulator) in accumulators.iter().enumerate() {
            let value = storage_to_nums(accumulator.storage())
                .first()
                .copied()
                .ok_or_else(|| provider_error("reduce_window reducer returned no value"))?;
            result[operand_index].push(value);
        }
    }
    operands
        .iter()
        .enumerate()
        .map(|(index, operand)| {
            HostArray::from_storage(
                output_shape.clone(),
                nums_to_storage(&result[index], operand.dtype()),
            )
            .map_err(host_error)
        })
        .collect()
}

fn storage_to_f64_vec(storage: &super::super::host_array::HostStorage) -> Vec<f64> {
    use super::super::host_array::HostStorage;
    match storage {
        HostStorage::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        HostStorage::I8(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::I16(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::I32(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::I64(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::U8(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::U16(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::U32(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::U64(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::F32(v) => v.iter().map(|&x| x as f64).collect(),
        HostStorage::F64(v) => v.clone(),
        HostStorage::C64(v) => v.iter().map(|x| x.re as f64).collect(),
        HostStorage::C128(v) => v.iter().map(|x| x.re).collect(),
    }
}

/// Host `lax.conv_general_dilated` (batch_group_count == 1).
#[allow(clippy::too_many_arguments)]
fn host_conv(
    lhs: &HostArray,
    rhs: &HostArray,
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
    strides: &[usize],
    padding: &[(i64, i64)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
    feature_group_count: usize,
) -> Result<HostArray, CoreIrError> {
    let lhs_shape = lhs.shape().to_vec();
    let rhs_shape = rhs.shape().to_vec();
    let spatial_rank = out_spec.len().saturating_sub(2);
    if lhs_spec.len() != spatial_rank + 2 || rhs_spec.len() != spatial_rank + 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "conv specs must have two batch/channel axes plus the spatial axes",
        )));
    }
    let axis_of = |spec: &str, needle: char| -> Result<usize, CoreIrError> {
        spec.find(needle).ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("conv spec {spec:?} is missing {needle:?}"),
            ))
        })
    };
    let lhs_batch_axis = axis_of(lhs_spec, 'N').or_else(|_| axis_of(lhs_spec, 'B'))?;
    let lhs_channel_axis = axis_of(lhs_spec, 'C')?;
    let rhs_out_axis = axis_of(rhs_spec, 'O')?;
    let rhs_in_axis = axis_of(rhs_spec, 'I')?;
    let out_batch_axis = axis_of(out_spec, 'N').or_else(|_| axis_of(out_spec, 'B'))?;
    let out_channel_axis = axis_of(out_spec, 'C')?;
    let mut lhs_spatial = Vec::with_capacity(spatial_rank);
    let mut rhs_spatial = Vec::with_capacity(spatial_rank);
    let mut out_spatial = Vec::with_capacity(spatial_rank);
    for spatial in 0..spatial_rank {
        let digit = char::from_digit(spatial as u32, 10).unwrap_or('0');
        lhs_spatial.push(axis_of(lhs_spec, digit)?);
        rhs_spatial.push(axis_of(rhs_spec, digit)?);
        out_spatial.push(axis_of(out_spec, digit)?);
    }
    let out_shape = super::lax::conv_output_shape(
        &lhs_shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect::<Vec<_>>(),
        &rhs_shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect::<Vec<_>>(),
        lhs_spec,
        rhs_spec,
        out_spec,
        strides,
        padding,
        lhs_dilation,
        rhs_dilation,
    )
    .map_err(CoreIrError::Source)?;
    let out_shape: Vec<usize> = out_shape
        .iter()
        .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
        .collect();
    let out_size: usize = out_shape.iter().product();
    let out_strides = super::super::host_array::row_major_strides(&out_shape);
    let lhs_strides = super::super::host_array::row_major_strides(&lhs_shape);
    let rhs_strides = super::super::host_array::row_major_strides(&rhs_shape);
    let lhs_values = storage_to_f64_vec(lhs.storage());
    let rhs_values = storage_to_f64_vec(rhs.storage());
    let in_channels_total = lhs_shape[lhs_channel_axis];
    let out_channels_total = rhs_shape[rhs_out_axis];
    if feature_group_count == 0
        || !in_channels_total.is_multiple_of(feature_group_count)
        || !out_channels_total.is_multiple_of(feature_group_count)
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "conv feature_group_count must divide both channel counts",
        )));
    }
    let in_per_group = in_channels_total / feature_group_count;
    let out_per_group = out_channels_total / feature_group_count;
    if rhs_shape[rhs_in_axis] != in_per_group {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "conv rhs input channels must equal in_channels / feature_group_count",
        )));
    }
    let kernel_shape: Vec<usize> = rhs_spatial.iter().map(|&axis| rhs_shape[axis]).collect();
    let kernel_size: usize = kernel_shape.iter().product();
    let kernel_strides = super::super::host_array::row_major_strides(&kernel_shape);
    let out_spatial_shape: Vec<usize> = out_spatial.iter().map(|&axis| out_shape[axis]).collect();
    let out_spatial_size: usize = out_spatial_shape.iter().product();
    let out_spatial_strides = super::super::host_array::row_major_strides(&out_spatial_shape);
    let batch_size = out_shape[out_batch_axis];
    let k_dim = kernel_size * in_per_group;
    let mut output = vec![0.0f64; out_size];

    if batch_size > 0 && out_spatial_size > 0 && k_dim > 0 && out_per_group > 0 {
        let mut out_spatial_coords = vec![0usize; spatial_rank];
        let mut spatial_coords = vec![0usize; spatial_rank];
        let mut lhs_spatial_coords = vec![0usize; spatial_rank];
        let mut out_spatial_base_offsets = Vec::with_capacity(out_spatial_size);
        for m in 0..out_spatial_size {
            let mut rem = m;
            let mut offset = 0usize;
            for dim in 0..spatial_rank {
                let c = rem.checked_div(out_spatial_strides[dim]).unwrap_or(0);
                rem %= out_spatial_strides[dim].max(1);
                offset += c * out_strides[out_spatial[dim]];
            }
            out_spatial_base_offsets.push(offset);
        }
        let mut col = vec![0.0f64; out_spatial_size * k_dim];
        let mut weights = vec![0.0f64; k_dim * out_per_group];
        for group in 0..feature_group_count {
            let mut w_all_finite = true;
            for kernel_flat in 0..kernel_size {
                let mut kr = kernel_flat;
                let mut rhs_spatial_base = 0usize;
                for dim in 0..spatial_rank {
                    let c = kr.checked_div(kernel_strides[dim]).unwrap_or(0);
                    kr %= kernel_strides[dim].max(1);
                    rhs_spatial_base += c * rhs_strides[rhs_spatial[dim]];
                }
                for in_local in 0..in_per_group {
                    let row = kernel_flat * in_per_group + in_local;
                    let rhs_in_base = rhs_spatial_base + in_local * rhs_strides[rhs_in_axis];
                    for out_local in 0..out_per_group {
                        let out_channel = group * out_per_group + out_local;
                        let v = rhs_values[rhs_in_base + out_channel * rhs_strides[rhs_out_axis]];
                        w_all_finite &= v.is_finite();
                        weights[row * out_per_group + out_local] = v;
                    }
                }
            }
            for batch in 0..batch_size {
                let lhs_batch_base = batch * lhs_strides[lhs_batch_axis];
                let out_batch_base = batch * out_strides[out_batch_axis];
                if w_all_finite {
                    col.fill(0.0);
                    for m in 0..out_spatial_size {
                        let mut rem = m;
                        for dim in 0..spatial_rank {
                            out_spatial_coords[dim] =
                                rem.checked_div(out_spatial_strides[dim]).unwrap_or(0);
                            rem %= out_spatial_strides[dim].max(1);
                        }
                        let col_row = &mut col[m * k_dim..(m + 1) * k_dim];
                        for kernel_flat in 0..kernel_size {
                            let mut kr = kernel_flat;
                            let mut inside = true;
                            for dim in 0..spatial_rank {
                                let sc = kr.checked_div(kernel_strides[dim]).unwrap_or(0);
                                kr %= kernel_strides[dim].max(1);
                                let (low, _) = padding.get(dim).copied().unwrap_or((0, 0));
                                let effective = out_spatial_coords[dim] as i64 * strides[dim] as i64
                                    - low
                                    + sc as i64 * rhs_dilation[dim] as i64;
                                let dilation = lhs_dilation[dim] as i64;
                                if effective < 0
                                    || effective % dilation != 0
                                    || effective / dilation >= lhs_shape[lhs_spatial[dim]] as i64
                                {
                                    inside = false;
                                    break;
                                }
                                lhs_spatial_coords[dim] = (effective / dilation) as usize;
                            }
                            if !inside {
                                continue;
                            }
                            let mut lhs_spatial_offset = lhs_batch_base;
                            for dim in 0..spatial_rank {
                                lhs_spatial_offset +=
                                    lhs_spatial_coords[dim] * lhs_strides[lhs_spatial[dim]];
                            }
                            let col_slice = &mut col_row
                                [kernel_flat * in_per_group..(kernel_flat + 1) * in_per_group];
                            for in_local in 0..in_per_group {
                                let in_channel = group * in_per_group + in_local;
                                col_slice[in_local] = lhs_values
                                    [lhs_spatial_offset + in_channel * lhs_strides[lhs_channel_axis]];
                            }
                        }
                    }
                    let gemm = crate::_src::linalg_adapter::matmul(
                        &col,
                        out_spatial_size,
                        k_dim,
                        &weights,
                        out_per_group,
                    );
                    for (m, &out_spatial_off) in out_spatial_base_offsets.iter().enumerate() {
                        let base = out_batch_base + out_spatial_off;
                        let gemm_row = &gemm[m * out_per_group..(m + 1) * out_per_group];
                        for out_local in 0..out_per_group {
                            let out_channel = group * out_per_group + out_local;
                            output[base + out_channel * out_strides[out_channel_axis]] =
                                gemm_row[out_local];
                        }
                    }
                } else {
                    // Preserve exact skip semantics for padded taps when weights contain NaN/Inf.
                    for m in 0..out_spatial_size {
                        let mut rem = m;
                        for dim in 0..spatial_rank {
                            out_spatial_coords[dim] =
                                rem.checked_div(out_spatial_strides[dim]).unwrap_or(0);
                            rem %= out_spatial_strides[dim].max(1);
                        }
                        let base = out_batch_base + out_spatial_base_offsets[m];
                        for out_local in 0..out_per_group {
                            let out_channel = group * out_per_group + out_local;
                            let mut acc = 0.0f64;
                            for kernel_flat in 0..kernel_size {
                                let mut kr = kernel_flat;
                                let mut inside = true;
                                for dim in 0..spatial_rank {
                                    let sc = kr.checked_div(kernel_strides[dim]).unwrap_or(0);
                                    kr %= kernel_strides[dim].max(1);
                                    spatial_coords[dim] = sc;
                                    let (low, _) = padding.get(dim).copied().unwrap_or((0, 0));
                                    let effective =
                                        out_spatial_coords[dim] as i64 * strides[dim] as i64 - low
                                            + sc as i64 * rhs_dilation[dim] as i64;
                                    let dilation = lhs_dilation[dim] as i64;
                                    if effective < 0
                                        || effective % dilation != 0
                                        || effective / dilation
                                            >= lhs_shape[lhs_spatial[dim]] as i64
                                    {
                                        inside = false;
                                        break;
                                    }
                                    lhs_spatial_coords[dim] = (effective / dilation) as usize;
                                }
                                if !inside {
                                    continue;
                                }
                                let mut lhs_off = lhs_batch_base;
                                let mut rhs_off = out_channel * rhs_strides[rhs_out_axis];
                                for dim in 0..spatial_rank {
                                    lhs_off +=
                                        lhs_spatial_coords[dim] * lhs_strides[lhs_spatial[dim]];
                                    rhs_off += spatial_coords[dim] * rhs_strides[rhs_spatial[dim]];
                                }
                                for in_local in 0..in_per_group {
                                    let in_channel = group * in_per_group + in_local;
                                    acc += lhs_values
                                        [lhs_off + in_channel * lhs_strides[lhs_channel_axis]]
                                        * rhs_values[rhs_off + in_local * rhs_strides[rhs_in_axis]];
                                }
                            }
                            output[base + out_channel * out_strides[out_channel_axis]] = acc;
                        }
                    }
                }
            }
        }
    }
    HostArray::from_storage(out_shape, nums_to_storage_from_f64(&output, lhs.dtype()))
        .map_err(host_error)
}

fn nums_to_storage_from_f64(values: &[f64], dtype: DType) -> super::super::host_array::HostStorage {
    use super::super::host_array::{Num, nums_to_storage};
    let nums: Vec<Num> = match dtype {
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 | DType::Bool => {
            values.iter().map(|&value| Num::I(value as i128)).collect()
        }
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => {
            values.iter().map(|&value| Num::U(value as u128)).collect()
        }
        DType::Complex64 | DType::Complex128 => {
            values.iter().map(|&value| Num::C(value, 0.0)).collect()
        }
        _ => values.iter().map(|&value| Num::F(value)).collect(),
    };
    nums_to_storage(&nums, dtype)
}
