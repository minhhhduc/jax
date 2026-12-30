use super::*;

pub(super) fn eval_lax_primitive(
    name: &str,
    arrays: &[NdArrayValue],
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
        "nextafter" => {
            use crate::_src::ndarray_host::{NdArrayStorage, broadcast_shapes};
            require_args(arrays, 2, name)?;
            let shape = broadcast_shapes(arrays[0].shape(), arrays[1].shape()).map_err(host_error)?;
            let lhs = arrays[0].broadcast_to(&shape).map_err(host_error)?;
            let rhs = arrays[1].broadcast_to(&shape).map_err(host_error)?;
            let storage = match (lhs.storage(), rhs.storage()) {
                (NdArrayStorage::F32(a), NdArrayStorage::F32(b)) => NdArrayStorage::F32(
                    a.iter()
                        .zip(b.iter())
                        .map(|(&x, &y)| {
                            if x.is_nan() || y.is_nan() {
                                f32::NAN
                            } else if x == y {
                                y
                            } else if y > x {
                                x.next_up()
                            } else {
                                x.next_down()
                            }
                        })
                        .collect(),
                ),
                (NdArrayStorage::F64(a), NdArrayStorage::F64(b)) => NdArrayStorage::F64(
                    a.iter()
                        .zip(b.iter())
                        .map(|(&x, &y)| {
                            if x.is_nan() || y.is_nan() {
                                f64::NAN
                            } else if x == y {
                                y
                            } else if y > x {
                                x.next_up()
                            } else {
                                x.next_down()
                            }
                        })
                        .collect(),
                ),
                _ => {
                    return Err(type_error(format!(
                        "nextafter requires matching float32/float64 dtypes, got {:?} and {:?}",
                        lhs.dtype(),
                        rhs.dtype()
                    )))
                }
            };
            single(NdArrayValue::from_storage(shape, storage).map_err(host_error)?)
        }
        "shift_left" | "shift_right_arithmetic" | "shift_right_logical" => {
            use crate::_src::ndarray_host::{NdArrayStorage, broadcast_shapes};
            require_args(arrays, 2, name)?;
            let shape = broadcast_shapes(arrays[0].shape(), arrays[1].shape()).map_err(host_error)?;
            let lhs_arr = arrays[0].broadcast_to(&shape).map_err(host_error)?;
            let rhs_arr = arrays[1].broadcast_to(&shape).map_err(host_error)?;
            let storage = match (lhs_arr.storage(), rhs_arr.storage()) {
                (NdArrayStorage::I32(lhs), NdArrayStorage::I32(rhs)) => {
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
                    NdArrayStorage::I32(out)
                }
                (NdArrayStorage::I64(lhs), NdArrayStorage::I64(rhs)) => {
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
                    NdArrayStorage::I64(out)
                }
                (NdArrayStorage::U32(lhs), NdArrayStorage::U32(rhs)) => {
                    let out = lhs
                        .iter()
                        .zip(rhs.iter())
                        .map(|(&x, &s)| {
                            if s >= 32 { 0 } else if name == "shift_left" { x.wrapping_shl(s) } else { x.wrapping_shr(s) }
                        })
                        .collect();
                    NdArrayStorage::U32(out)
                }
                (NdArrayStorage::U64(lhs), NdArrayStorage::U64(rhs)) => {
                    let out = lhs
                        .iter()
                        .zip(rhs.iter())
                        .map(|(&x, &s)| {
                            if s >= 64 { 0 } else if name == "shift_left" { x.wrapping_shl(s as u32) } else { x.wrapping_shr(s as u32) }
                        })
                        .collect();
                    NdArrayStorage::U64(out)
                }
                _ => {
                    return Err(type_error(format!(
                        "{name} supports matching I32/I64/U32/U64 host arrays"
                    )));
                }
            };
            single(NdArrayValue::from_storage(shape, storage).map_err(host_error)?)
        }
        "abs" => {
            require_args(arrays, 1, name)?;
            single(reference::abs(&arrays[0]).map_err(host_error)?)
        }
        "relu" => {
            use crate::_src::ndarray_host::NdArrayStorage;
            require_args(arrays, 1, name)?;
            let zero = NdArrayValue::from_storage(
                vec![],
                match arrays[0].dtype() {
                    DType::Float64 => NdArrayStorage::F64(vec![0.0]),
                    DType::Float32 => NdArrayStorage::F32(vec![0.0]),
                    DType::Int64 => NdArrayStorage::I64(vec![0]),
                    DType::Int32 => NdArrayStorage::I32(vec![0]),
                    DType::Int16 => NdArrayStorage::I16(vec![0]),
                    DType::Int8 => NdArrayStorage::I8(vec![0]),
                    DType::Uint64 => NdArrayStorage::U64(vec![0]),
                    DType::Uint32 => NdArrayStorage::U32(vec![0]),
                    DType::Uint16 => NdArrayStorage::U16(vec![0]),
                    DType::Uint8 => NdArrayStorage::U8(vec![0]),
                    _ => NdArrayStorage::F32(vec![0.0]),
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
            use crate::_src::ndarray_host::NdArrayStorage;
            use num_complex::{Complex32, Complex64};
            let to_even = param_int(params, "rounding_method")
                .map_err(CoreIrError::Source)?
                .is_some_and(|v| v == BigInt::from(1));
            let arr = &arrays[0];
            let storage = match arr.storage() {
                NdArrayStorage::F32(v) => NdArrayStorage::F32(
                    v.iter()
                        .map(|a: &f32| if to_even { a.round_ties_even() } else { a.round() })
                        .collect(),
                ),
                NdArrayStorage::F64(v) => NdArrayStorage::F64(
                    v.iter()
                        .map(|a: &f64| if to_even { a.round_ties_even() } else { a.round() })
                        .collect(),
                ),
                NdArrayStorage::C64(v) => NdArrayStorage::C64(
                    v.iter()
                        .map(|c| {
                            if to_even {
                                Complex32::new(c.re.round_ties_even(), c.im.round_ties_even())
                            } else {
                                Complex32::new(c.re.round(), c.im.round())
                            }
                        })
                        .collect(),
                ),
                NdArrayStorage::C128(v) => NdArrayStorage::C128(
                    v.iter()
                        .map(|c| {
                            if to_even {
                                Complex64::new(c.re.round_ties_even(), c.im.round_ties_even())
                            } else {
                                Complex64::new(c.re.round(), c.im.round())
                            }
                        })
                        .collect(),
                ),
                other => other.clone(),
            };
            single(NdArrayValue::from_storage(arr.shape().to_vec(), storage).map_err(host_error)?)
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
                .ok_or_else(|| type_error("convert_element_type requires new_dtype"))?;
            single(arrays[0].cast(dtype).map_err(host_error)?)
        }
        "bitcast_convert_type" => {
            require_args(arrays, 1, name)?;
            let dtype = param_dtype(params, "new_dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("bitcast_convert_type requires new_dtype"))?;
            single(reference::bitcast_convert_type(&arrays[0], dtype).map_err(host_error)?)
        }
        "reshape" => {
            require_args(arrays, 1, name)?;
            let new_sizes = param_ints(params, "new_sizes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("reshape requires new_sizes"))?;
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
                .ok_or_else(|| type_error("broadcast_in_dim requires shape"))?;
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
                .ok_or_else(|| type_error("transpose requires permutation"))?;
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
                .ok_or_else(|| type_error("slice requires start_indices"))?;
            let limits = param_ints(params, "limit_indices")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("slice requires limit_indices"))?;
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
                return Err(type_error(
                    "dynamic_slice expects an operand and starts",
                ));
            }
            let sizes = param_ints(params, "slice_sizes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("dynamic_slice requires slice_sizes"))?;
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
                return Err(type_error(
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
                .ok_or_else(|| type_error("pad requires padding_config"))?;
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
                return Err(type_error("concatenate expects at least one operand"));
            }
            let dimension = param_int(params, "dimension")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("concatenate requires dimension"))?;
            let dimension = to_usize(&dimension, "concatenate dimension")?;
            single(NdArrayValue::concatenate(arrays, dimension).map_err(host_error)?)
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
                .ok_or_else(|| type_error("split requires sizes"))?;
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
                .ok_or_else(|| type_error("iota requires shape"))?;
            let dtype = param_dtype(params, "dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("iota requires dtype"))?;
            let dimension = param_int(params, "dimension")
                .map_err(CoreIrError::Source)?
                .unwrap_or_else(|| BigInt::from(0));
            single(host_iota(&shape, dtype, dimension)?)
        }
        "select_n" => {
            if arrays.len() < 2 {
                return Err(type_error("select requires at least one case"));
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
                .ok_or_else(|| type_error("broadcast_to requires shape"))?;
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
                .and_then(|value| value.downcast_ref::<crate::_src::core::Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat requires a jaxpr parameter"))?;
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
            let mut provider = NdArrayEvalProvider;
            let outs =
                crate::_src::core::eval_jaxpr(&jaxpr, &consts, &values, false, &mut provider)
                    .map_err(|error| match error {
                        crate::_src::core::JaxprError::Core(error) => error,
                        other => type_error(other.to_string()),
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
                .ok_or_else(|| type_error("argmin/argmax requires axes"))?;
            if axes.len() != 1 {
                return Err(type_error("argmin/argmax requires exactly one axis"));
            }
            let axis = to_usize(&axes[0], "argmin/argmax axis")?;
            let index_dtype = param_dtype(params, "index_dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("argmin/argmax requires index_dtype"))?;
            let op = if name == "argmax" {
                crate::_src::ndarray_host::ArgReduceOp::Max
            } else {
                crate::_src::ndarray_host::ArgReduceOp::Min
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
                return Err(type_error("empty takes no operands"));
            }
            let shape: Vec<usize> = param_ints(params, "shape")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default()
                .iter()
                .map(|dim| to_usize(dim, "shape dimension"))
                .collect::<Result<_, _>>()?;
            let dtype = crate::_src::lax::lax::param_dtype(params, "dtype")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("empty requires a dtype"))?;
            single(
                NdArrayValue::zeros(shape, dtype)
                    .map_err(|error| type_error(error.to_string()))?,
            )
        }
        "scaled_dot" => {
            require_args(arrays, 4, name)?;
            let dimension_numbers = param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let preferred =
                crate::_src::lax::lax::param_dtype(params, "preferred_element_type").map_err(CoreIrError::Source)?;
            let values: Vec<CoreIrValue> = arrays
                .iter()
                .cloned()
                .map(|array| Arc::new(array) as CoreIrValue)
                .collect();
            let out = crate::_src::lax::scaled_dot::scaled_dot_impl(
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
                return Err(type_error("sort requires at least one operand"));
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
                return Err(type_error("sort requires a non-scalar operand"));
            }
            let axis = if dimension < 0 {
                (rank + dimension) as usize
            } else {
                dimension as usize
            };
            if axis >= rank as usize {
                return Err(type_error(format!(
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
            let numbers = crate::_src::lax::lax::gather_numbers(params).map_err(CoreIrError::Source)?;
            let slice_sizes = param_ints(params, "slice_sizes")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("gather requires slice_sizes"))?;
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
                            any.downcast_ref::<crate::_src::lax::lax::GatherScatterMode>()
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
                        .downcast_ref::<NdArrayValue>()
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
            let numbers = crate::_src::lax::lax::scatter_numbers(params).map_err(CoreIrError::Source)?;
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
                            any.downcast_ref::<crate::_src::lax::lax::GatherScatterMode>()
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
                return Err(type_error("cond requires a branch index"));
            }
            let branches = crate::_src::lax::lax::read_branches(params).map_err(CoreIrError::Source)?;
            let index = match arrays[0].storage() {
                crate::_src::ndarray_host::NdArrayStorage::I32(values) => {
                    values.first().copied().unwrap_or(0) as usize
                }
                crate::_src::ndarray_host::NdArrayStorage::I64(values) => {
                    values.first().copied().unwrap_or(0) as usize
                }
                other => {
                    return Err(type_error(format!(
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
                crate::_src::lax::lax::read_jaxpr_param(params, "cond_jaxpr").map_err(CoreIrError::Source)?;
            let body_jaxpr =
                crate::_src::lax::lax::read_jaxpr_param(params, "body_jaxpr").map_err(CoreIrError::Source)?;
            let cond_nconsts = param_int(params, "cond_nconsts")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
                .unwrap_or(0);
            let body_nconsts = param_int(params, "body_nconsts")
                .map_err(CoreIrError::Source)?
                .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
                .unwrap_or(0);
            if arrays.len() < cond_nconsts + body_nconsts {
                return Err(type_error(
                    "while requires cond consts, body consts and the carry",
                ));
            }
            let (cond_consts, rest) = arrays.split_at(cond_nconsts);
            let (body_consts, carry) = rest.split_at(body_nconsts);
            let mut carry: Vec<NdArrayValue> = carry.to_vec();
            loop {
                let mut cond_args: Vec<NdArrayValue> = cond_consts.to_vec();
                cond_args.extend(carry.iter().cloned());
                let cond_outs = eval_host_jaxpr(&cond_jaxpr, &cond_args)?;
                let pred = match cond_outs.first().map(|array| array.storage()) {
                    Some(crate::_src::ndarray_host::NdArrayStorage::Bool(values)) => {
                        values.first().copied().unwrap_or(false)
                    }
                    other => {
                        return Err(type_error(format!(
                            "while cond jaxpr must return a boolean, got {other:?}"
                        )));
                    }
                };
                if !pred {
                    break;
                }
                let mut body_args: Vec<NdArrayValue> = body_consts.to_vec();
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
                return Err(type_error(
                    "reduce_window requires operands and init_values in equal numbers",
                ));
            }
            let n = arrays.len() / 2;
            let operands = &arrays[..n];
            let inits = &arrays[n..];
            let jaxpr =
                crate::_src::lax::lax::read_jaxpr_param(params, "jaxpr").map_err(CoreIrError::Source)?;
            let dimensions = param_ints(params, "window_dimensions")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| type_error("reduce_window requires window_dimensions"))?;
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
            let padding = crate::_src::lax::lax::param_padding_config(params, "padding")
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
        "fft" => Err(CoreIrError::UnsupportedProvider { operation: "fft" }),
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
                    .ok_or_else(|| type_error(format!("{name} requires window_dimensions")))?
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
            let padding = crate::_src::lax::lax::param_padding_config(params, "padding")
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
                .ok_or_else(|| type_error("windowed reduction produced no result"))?;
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
                    .ok_or_else(|| type_error(format!("conv requires {key}")))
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
            let padding = crate::_src::lax::lax::param_padding_config(params, "padding")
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
                return Err(type_error(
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
            crate::_src::lax::lax::check_reduction_axes(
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
        "reduce" => Err(type_error(format!(
            "{name} has no host execution path; use the native backend"
        ))),
        "psum" | "pmax" | "pmin" | "pxor" => Err(type_error(format!(
            "{name} requires a mapped axis context/device mesh; the host-array provider cannot \
             execute collectives"
        ))),
        other => Err(type_error(format!(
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

/// Value provider for dynamic tracing over [`NdArrayValue`], [`Array`], and
/// [`DynamicJaxprTracer`] values.
pub(crate) struct HostPartialEvalValueProvider;

impl PartialEvalValueProvider for HostPartialEvalValueProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>() {
            return Ok(tracer.aval());
        }
        if let Some(array) = val.downcast_ref::<NdArrayValue>() {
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
        Err(type_error(
            "dynamic tracing received an unsupported non-array value",
        ))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<DynamicJaxprTracer>().is_some()
            || val.downcast_ref::<NdArrayValue>().is_some()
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

