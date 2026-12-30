use super::*;

/// Cumulative operation kind for [`NdArrayValue::cumulative`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CumulativeOp {
    Sum,
    Prod,
}

fn combine_nums(left: Num, right: Num, op: CumulativeOp) -> Num {
    let complex = |value: Num| -> (f64, f64) {
        match value {
            Num::C(re, im) => (re, im),
            Num::F(inner) => (inner, 0.0),
            Num::I(inner) => (inner as f64, 0.0),
            Num::U(inner) => (inner as f64, 0.0),
        }
    };
    if matches!(left, Num::C(..)) || matches!(right, Num::C(..)) {
        let (lr, li) = complex(left);
        let (rr, ri) = complex(right);
        return match op {
            CumulativeOp::Sum => Num::C(lr + rr, li + ri),
            CumulativeOp::Prod => Num::C(lr * rr - li * ri, lr * ri + li * rr),
        };
    }
    match (left, right) {
        (Num::I(lhs), Num::I(rhs)) => match op {
            CumulativeOp::Sum => Num::I(lhs + rhs),
            CumulativeOp::Prod => Num::I(lhs * rhs),
        },
        (Num::U(lhs), Num::U(rhs)) => match op {
            CumulativeOp::Sum => Num::U(lhs + rhs),
            CumulativeOp::Prod => Num::U(lhs * rhs),
        },
        (lhs, rhs) => {
            let lhs = match lhs {
                Num::F(inner) => inner,
                Num::I(inner) => inner as f64,
                Num::U(inner) => inner as f64,
                Num::C(re, _) => re,
            };
            let rhs = match rhs {
                Num::F(inner) => inner,
                Num::I(inner) => inner as f64,
                Num::U(inner) => inner as f64,
                Num::C(re, _) => re,
            };
            Num::F(match op {
                CumulativeOp::Sum => lhs + rhs,
                CumulativeOp::Prod => lhs * rhs,
            })
        }
    }
}

/// Arg-reduction kind for [`NdArrayValue::argreduce`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArgReduceOp {
    Max,
    Min,
}

fn is_nan_num(value: Num) -> bool {
    match value {
        Num::F(inner) => inner.is_nan(),
        Num::C(re, im) => re.is_nan() || im.is_nan(),
        Num::I(_) | Num::U(_) => false,
    }
}

fn compare_nums(left: Num, right: Num) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    fn float(value: Num) -> f64 {
        match value {
            Num::I(inner) => inner as f64,
            Num::U(inner) => inner as f64,
            Num::F(inner) => inner,
            Num::C(re, _) => re,
        }
    }
    let left_float = matches!(left, Num::F(_) | Num::C(..));
    let right_float = matches!(right, Num::F(_) | Num::C(..));
    let left_value = float(left);
    let right_value = float(right);
    if left_value.is_nan() || right_value.is_nan() {
        // NaN sorts above every value, and equal NaNs keep the first index.
        return match (left_value.is_nan(), right_value.is_nan()) {
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => Ordering::Equal,
        };
    }
    if left_float || right_float {
        left_value.total_cmp(&right_value)
    } else {
        match (left, right) {
            (Num::I(lhs), Num::I(rhs)) => lhs.cmp(&rhs),
            (Num::U(lhs), Num::U(rhs)) => lhs.cmp(&rhs),
            (Num::I(lhs), Num::U(rhs)) => lhs.cmp(&i128::try_from(rhs).unwrap_or(i128::MAX)),
            (Num::U(lhs), Num::I(rhs)) => i128::try_from(lhs).unwrap_or(i128::MAX).cmp(&rhs),
            _ => Ordering::Equal,
        }
    }
}

/// Reduction operations implemented by the host-array layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReduceOp {
    Sum,
    Prod,
    Max,
    Min,
    Any,
    All,
    Mean,
}

fn normalize_axes(axes: Option<&[isize]>, ndim: usize) -> Result<Vec<usize>, NdArrayValueError> {
    let Some(axes) = axes else {
        return Ok((0..ndim).collect());
    };
    let mut out = Vec::with_capacity(axes.len());
    for axis in axes {
        let normalized = if *axis < 0 {
            let shifted = ndim as isize + *axis;
            if shifted < 0 {
                return Err(NdArrayValueError::AxisOutOfBounds {
                    axis: axis.unsigned_abs(),
                    ndim,
                });
            }
            shifted as usize
        } else {
            *axis as usize
        };
        if normalized >= ndim && ndim != 0 {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis: normalized,
                ndim,
            });
        }
        if !out.contains(&normalized) {
            out.push(normalized);
        }
    }
    out.sort_unstable();
    Ok(out)
}

fn num_truth(value: Num) -> bool {
    match value {
        Num::I(inner) => inner != 0,
        Num::U(inner) => inner != 0,
        Num::F(inner) => inner != 0.0,
        Num::C(re, im) => re != 0.0 || im != 0.0,
    }
}

fn nan_num(dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        Num::C(f64::NAN, f64::NAN)
    } else if is_float_dtype(dtype) {
        Num::F(f64::NAN)
    } else {
        num_zero(dtype)
    }
}

fn min_num(dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        Num::C(f64::NEG_INFINITY, f64::NEG_INFINITY)
    } else if is_float_dtype(dtype) {
        Num::F(f64::NEG_INFINITY)
    } else if dtype == DType::Bool {
        Num::I(0)
    } else if is_signed_dtype(dtype) {
        Num::I(-(1i128 << (int_bits(dtype) - 1)))
    } else {
        Num::U(0)
    }
}

fn max_num(dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        Num::C(f64::INFINITY, f64::INFINITY)
    } else if is_float_dtype(dtype) {
        Num::F(f64::INFINITY)
    } else if dtype == DType::Bool {
        Num::I(1)
    } else if is_signed_dtype(dtype) {
        Num::I((1i128 << (int_bits(dtype) - 1)) - 1)
    } else {
        Num::U((1u128 << int_bits(dtype)) - 1)
    }
}

fn mean_num(value: Num, dtype: DType, count: usize) -> Num {
    if is_complex_dtype(dtype) {
        let (re, im) = match value {
            Num::C(re, im) => (re, im),
            _ => (num_to_f64(value), 0.0),
        };
        Num::C(re / count as f64, im / count as f64)
    } else {
        Num::F(num_to_f64(value) / count as f64)
    }
}

fn accumulation_dtype(op: ReduceOp, dtype: DType) -> DType {
    match op {
        ReduceOp::Any | ReduceOp::All => DType::Bool,
        ReduceOp::Mean => match dtype {
            DType::Float32 => DType::Float32,
            DType::Complex64 => DType::Complex64,
            DType::Complex128 => DType::Complex128,
            _ => DType::Float64,
        },
        ReduceOp::Sum | ReduceOp::Prod => match dtype {
            DType::Bool | DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => DType::Int64,
            DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => DType::Uint64,
            other => other,
        },
        ReduceOp::Max | ReduceOp::Min => dtype,
    }
}

pub(crate) fn num_ordering(left: Num, right: Num, dtype: DType) -> Option<std::cmp::Ordering> {
    if is_complex_dtype(dtype) {
        let (left_re, left_im) = match left {
            Num::C(re, im) => (re, im),
            _ => unreachable!(),
        };
        let (right_re, right_im) = match right {
            Num::C(re, im) => (re, im),
            _ => unreachable!(),
        };
        return left_re
            .partial_cmp(&right_re)
            .and_then(|ordering| match ordering {
                std::cmp::Ordering::Equal => {
                    if left_im.is_nan() || right_im.is_nan() {
                        None
                    } else {
                        left_im.partial_cmp(&right_im)
                    }
                }
                other => Some(other),
            });
    }
    if is_float_dtype(dtype) {
        let left = num_to_f64(left);
        let right = num_to_f64(right);
        return left.partial_cmp(&right);
    }
    if is_signed_dtype(dtype) {
        return Some(num_to_i128(left).cmp(&num_to_i128(right)));
    }
    Some(num_to_u128(left).cmp(&num_to_u128(right)))
}

fn num_zero(dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        Num::C(0.0, 0.0)
    } else if is_float_dtype(dtype) {
        Num::F(0.0)
    } else if is_signed_dtype(dtype) {
        Num::I(0)
    } else {
        Num::U(0)
    }
}

fn num_one(dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        Num::C(1.0, 0.0)
    } else if is_float_dtype(dtype) {
        Num::F(1.0)
    } else if is_signed_dtype(dtype) {
        Num::I(1)
    } else {
        Num::U(1)
    }
}

fn num_add(left: Num, right: Num, dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        let (a_re, a_im) = match left {
            Num::C(re, im) => (re, im),
            _ => (num_to_f64(left), 0.0),
        };
        let (b_re, b_im) = match right {
            Num::C(re, im) => (re, im),
            _ => (num_to_f64(right), 0.0),
        };
        return Num::C(a_re + b_re, a_im + b_im);
    }
    if is_float_dtype(dtype) {
        return Num::F(num_to_f64(left) + num_to_f64(right));
    }
    if is_signed_dtype(dtype) {
        return Num::I(num_to_i128(left).wrapping_add(num_to_i128(right)));
    }
    Num::U(num_to_u128(left).wrapping_add(num_to_u128(right)))
}

fn num_mul(left: Num, right: Num, dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        let a = complex_from_num(left);
        let b = complex_from_num(right);
        let product = a * b;
        return Num::C(product.re, product.im);
    }
    if is_float_dtype(dtype) {
        return Num::F(num_to_f64(left) * num_to_f64(right));
    }
    if is_signed_dtype(dtype) {
        return Num::I(num_to_i128(left).wrapping_mul(num_to_i128(right)));
    }
    Num::U(num_to_u128(left).wrapping_mul(num_to_u128(right)))
}

fn complex_from_num(value: Num) -> Complex64 {
    match value {
        Num::C(re, im) => Complex64::new(re, im),
        other => Complex64::new(num_to_f64(other), 0.0),
    }
}

impl NdArrayValue {
    /// Source reductions (`sum`, `prod`, `max`, `min`, `any`, `all`, `mean`).
    ///
    /// `axes == None` reduces every axis, like the source default.
    pub fn reduce(&self,
    op: ReduceOp,
    axes: Option<&[isize]>,
    keepdims: bool,) -> Result<Self, NdArrayValueError> {
            let axes = normalize_axes(axes, self.ndim())?;
            let dtype = self.dtype();
            let out_dtype = accumulation_dtype(op, dtype);
            if matches!(op, ReduceOp::Max | ReduceOp::Min)
                && axes.iter().any(|&axis| self.shape[axis] == 0)
            {
                return Err(NdArrayValueError::Message(
                    "zero-size array to reduction operation which has no identity".to_owned(),
                ));
            }
            let count: usize = axes.iter().map(|&axis| self.shape[axis]).product();
            let mut array = match op {
                ReduceOp::Any | ReduceOp::All => self.cast(DType::Bool)?.as_ndarray(),
                ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Mean => self.cast(out_dtype)?.as_ndarray(),
                ReduceOp::Max | ReduceOp::Min => self.as_ndarray(),
            };
            let init = match op {
                ReduceOp::Sum | ReduceOp::Mean => num_zero(out_dtype),
                ReduceOp::Prod => num_one(out_dtype),
                ReduceOp::Any => Num::I(0),
                ReduceOp::All => Num::I(1),
                ReduceOp::Max => min_num(out_dtype),
                ReduceOp::Min => max_num(out_dtype),
            };
            let combine = |accumulator: Num, value: Num| -> Num {
                match op {
                    ReduceOp::Any => Num::I(i128::from(num_truth(accumulator) || num_truth(value))),
                    ReduceOp::All => Num::I(i128::from(num_truth(accumulator) && num_truth(value))),
                    ReduceOp::Sum | ReduceOp::Mean => num_add(accumulator, value, out_dtype),
                    ReduceOp::Prod => num_mul(accumulator, value, out_dtype),
                    ReduceOp::Max | ReduceOp::Min => {
                        if is_nan_num(accumulator) || is_nan_num(value) {
                            return nan_num(out_dtype);
                        }
                        let keep_value = match num_ordering(value, accumulator, out_dtype) {
                            Some(ordering) if op == ReduceOp::Max => ordering.is_gt(),
                            Some(ordering) => ordering.is_lt(),
                            None => false,
                        };
                        if keep_value { value } else { accumulator }
                    }
                }
            };
            for axis in axes.iter().rev() {
                array = array.fold_axis(Axis(*axis), init, |&accumulator, &value| combine(accumulator, value));
            }
            if op == ReduceOp::Mean {
                if count == 0 {
                    array.mapv_inplace(|_| nan_num(out_dtype));
                } else {
                    array.mapv_inplace(|value| mean_num(value, out_dtype, count));
                }
            }
            if keepdims {
                for axis in &axes {
                    array.insert_axis_inplace(Axis(*axis));
                }
            }
            Ok(Self::from_ndarray(array, out_dtype))
        }

    /// Source `np.sum`.
    pub fn sum(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Sum, axes, keepdims)
    }

    /// Source `np.prod`.
    pub fn prod(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Prod, axes, keepdims)
    }

    /// Source `np.max`.
    pub fn max(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Max, axes, keepdims)
    }

    /// Source `np.min`.
    pub fn min(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Min, axes, keepdims)
    }

    /// Source `np.any`.
    pub fn any(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Any, axes, keepdims)
    }

    /// Source `np.all`.
    pub fn all(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::All, axes, keepdims)
    }

    /// Source `np.mean`.
    pub fn mean(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Mean, axes, keepdims)
    }
}
impl NdArrayValue {
    /// Source `np.where(cond, x, y)`; all three operands broadcast.
    pub fn where_select(
        cond: &NdArrayValue,
        x: &NdArrayValue,
        y: &NdArrayValue,
    ) -> Result<Self, NdArrayValueError> {
        let shape = broadcast_shapes(&cond.shape, &x.shape)?;
        let shape = broadcast_shapes(&shape, &y.shape)?;
        let cond = cond.broadcast_cow(&shape)?;
        let x = x.broadcast_cow(&shape)?;
        let y = y.broadcast_cow(&shape)?;
        let promoted = numpy_promote(x.dtype(), y.dtype())?;
        let x = x.cast_cow(promoted)?;
        let y = y.cast_cow(promoted)?;
        let cond_array = cond.as_ndarray();
        let x_array = x.as_ndarray();
        let y_array = y.as_ndarray();
        let out = Zip::from(&cond_array)
            .and(&x_array)
            .and(&y_array)
            .map_collect(|cond, x, y| if bool_value(*cond) { *x } else { *y });
        Self::from_parts(shape, nums_to_storage(
            &out.iter().copied().collect::<Vec<_>>(),
            promoted,
        ))
    }

    /// Source `np.take(array, indices, axis)` for a 1-D index array.
    pub fn take(&self, indices: &[i64], axis: usize) -> Result<Self, NdArrayValueError> {
        if axis >= self.ndim() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis,
                ndim: self.ndim(),
            });
        }
        let axis_size = self.shape[axis];
        let mut normalized = Vec::with_capacity(indices.len());
        for index in indices {
            let value = if *index < 0 {
                axis_size as i128 + i128::from(*index)
            } else {
                i128::from(*index)
            };
            if value < 0 || value >= axis_size as i128 {
                return Err(NdArrayValueError::Message(format!(
                    "index {index} is out of bounds for size {axis_size}"
                )));
            }
            normalized.push(value as usize);
        }
        let mut out_shape = self.shape.clone();
        out_shape[axis] = normalized.len();
        let dtype = self.dtype();
        let array = self.as_ndarray().select(Axis(axis), &normalized);
        let _ = out_shape;
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Cumulative sum/product along one axis (`jnp.cumsum`/`cumprod` kernels).
    pub fn cumulative(&self, op: CumulativeOp, axis: usize) -> Result<Self, NdArrayValueError> {
        if axis >= self.ndim() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis,
                ndim: self.ndim(),
            });
        }
        let dtype = self.dtype();
        let mut array = self.as_ndarray();
        array.accumulate_axis_inplace(Axis(axis), |&previous, current| {
            *current = combine_nums(previous, *current, op);
        });
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Source `np.argmax`/`np.argmin` reduced along one axis.
    ///
    /// NaNs compare as larger than every non-NaN value (so they win both
    /// argmax and argmin), and ties keep the first occurrence, matching NumPy.
    pub fn argreduce(&self, op: ArgReduceOp, axis: usize) -> Result<Self, NdArrayValueError> {
        if axis >= self.ndim() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis,
                ndim: self.ndim(),
            });
        }
        let axis_size = self.shape[axis];
        if axis_size == 0 {
            return Err(NdArrayValueError::Message(
                "attempt to get argmax/argmin of an empty sequence".to_owned(),
            ));
        }
        let out = self.as_ndarray().map_axis(Axis(axis), |lane| {
            let mut best = 0usize;
            let mut best_value = lane[0];
            for (index, candidate) in lane.iter().enumerate().skip(1) {
                let ordering = compare_nums(*candidate, best_value);
                let candidate_nan = is_nan_num(*candidate);
                let best_nan = is_nan_num(best_value);
                let better = match op {
                    ArgReduceOp::Max => ordering.is_gt(),
                    ArgReduceOp::Min => {
                        if candidate_nan && !best_nan {
                            true
                        } else if best_nan {
                            false
                        } else {
                            ordering.is_lt()
                        }
                    }
                };
                if better {
                    best = index;
                    best_value = *candidate;
                }
            }
            Num::I(best as i128)
        });
        Ok(Self::from_ndarray(out, DType::Int64))
    }

    /// Source `np.concatenate(arrays, axis)`.
    pub fn concatenate(arrays: &[NdArrayValue], axis: usize) -> Result<Self, NdArrayValueError> {
        let Some(first) = arrays.first() else {
            return Err(NdArrayValueError::Message(
                "need at least one array to concatenate".to_owned(),
            ));
        };
        let ndim = first.ndim();
        if axis >= ndim {
            return Err(NdArrayValueError::AxisOutOfBounds { axis, ndim });
        }
        let dtype = numpy_result_type(&arrays.iter().map(NdArrayValue::dtype).collect::<Vec<_>>())?;
        let mut out_shape = first.shape.clone();
        out_shape[axis] = 0;
        for array in arrays {
            if array.ndim() != ndim {
                return Err(NdArrayValueError::Message(format!(
                    "all the input arrays must have same number of dimensions, but the array at \
                     index 0 has {ndim} dimension(s) and the array at index ? has {} dimension(s)",
                    array.ndim()
                )));
            }
            for dim in 0..ndim {
                if dim != axis && array.shape[dim] != first.shape[dim] {
                    return Err(NdArrayValueError::Message(format!(
                        "all the input array dimensions except for the concatenation axis must \
                         match exactly, but along dimension {dim}, the array at index 0 has size \
                         {} and the array at index ? has size {}",
                        first.shape[dim], array.shape[dim]
                    )));
                }
            }
            out_shape[axis] += array.shape[axis];
        }
        let _ = out_shape;
        let casted: Vec<NdArrayValue> = arrays
            .iter()
            .map(|array| array.cast(dtype))
            .collect::<Result<_, _>>()?;
        let ndarrays: Vec<ArrayD<Num>> = casted.iter().map(NdArrayValue::as_ndarray).collect();
        let views: Vec<ArrayViewD<'_, Num>> = ndarrays.iter().map(|a| a.view()).collect();
        let out = ndarray::concatenate(Axis(axis), &views)
            .map_err(|error| NdArrayValueError::Message(error.to_string()))?;
        Ok(Self::from_ndarray(out, dtype))
    }

    /// Source `np.stack(arrays, axis)`.
    pub fn stack(arrays: &[NdArrayValue], axis: usize) -> Result<Self, NdArrayValueError> {
        let Some(first) = arrays.first() else {
            return Err(NdArrayValueError::Message(
                "need at least one array to stack".to_owned(),
            ));
        };
        let ndim = first.ndim() + 1;
        if axis >= ndim {
            return Err(NdArrayValueError::AxisOutOfBounds { axis, ndim });
        }
        for array in arrays {
            if array.shape != first.shape {
                return Err(NdArrayValueError::Message(
                    "all input arrays must have the same shape".to_owned(),
                ));
            }
        }
        let dtype = numpy_result_type(&arrays.iter().map(NdArrayValue::dtype).collect::<Vec<_>>())?;
        let casted: Vec<NdArrayValue> = arrays
            .iter()
            .map(|array| array.cast(dtype))
            .collect::<Result<_, _>>()?;
        let ndarrays: Vec<ArrayD<Num>> = casted.iter().map(NdArrayValue::as_ndarray).collect();
        let views: Vec<ArrayViewD<'_, Num>> = ndarrays.iter().map(|a| a.view()).collect();
        let out = ndarray::stack(Axis(axis), &views)
            .map_err(|error| NdArrayValueError::Message(error.to_string()))?;
        Ok(Self::from_ndarray(out, dtype))
    }

    /// Source `np.matmul` for 1-D and 2-D operands.
    pub fn matmul(&self, other: &NdArrayValue) -> Result<Self, NdArrayValueError> {
        let dtype = numpy_promote(self.dtype(), other.dtype())?;
        let left = self.cast(dtype)?;
        let right = other.cast(dtype)?;
        let (left_rows, left_cols, left_was_vector) = match left.shape() {
            [k] => (1usize, *k, true),
            [m, k] => (*m, *k, false),
            _ => {
                return Err(NdArrayValueError::Message(
                    "matmul currently supports 1-D and 2-D operands".to_owned(),
                ));
            }
        };
        let (right_rows, right_cols, right_was_vector) = match right.shape() {
            [k] => (*k, 1usize, true),
            [k, n] => (*k, *n, false),
            _ => {
                return Err(NdArrayValueError::Message(
                    "matmul currently supports 1-D and 2-D operands".to_owned(),
                ));
            }
        };
        if left_cols != right_rows {
            return Err(NdArrayValueError::Message(format!(
                "matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc \
                 signature (m?,n),(n,p?)->(m?,p?) (size {} is different from {})",
                left_cols, right_rows
            )));
        }
        let out_storage = match (left.storage(), right.storage()) {
            (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) if dtype == DType::Float64 => {
                let l = Array2::from_shape_vec((left_rows, left_cols), lv.clone())
                    .expect("left matmul shape");
                let r = Array2::from_shape_vec((right_rows, right_cols), rv.clone())
                    .expect("right matmul shape");
                let out = l.dot(&r);
                NdArrayStorage::F64(out.iter().copied().collect())
            }
            (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) if dtype == DType::Float32 => {
                let l = Array2::from_shape_vec((left_rows, left_cols), lv.clone())
                    .expect("left matmul shape");
                let r = Array2::from_shape_vec((right_rows, right_cols), rv.clone())
                    .expect("right matmul shape");
                let out = l.dot(&r);
                NdArrayStorage::F32(out.iter().copied().collect())
            }
            _ => {
                let left_values = storage_to_nums(left.storage());
                let right_values = storage_to_nums(right.storage());
                let mut out = Vec::with_capacity(left_rows * right_cols);
                for row in 0..left_rows {
                    for col in 0..right_cols {
                        let mut accumulator = num_zero(dtype);
                        for inner in 0..left_cols {
                            let product = num_mul(
                                left_values[row * left_cols + inner],
                                right_values[inner * right_cols + col],
                                dtype,
                            );
                            accumulator = num_add(accumulator, product, dtype);
                        }
                        out.push(accumulator);
                    }
                }
                nums_to_storage(&out, dtype)
            }
        };
        let out_shape = match (left_was_vector, right_was_vector) {
            (true, true) => Vec::new(),
            (true, false) => vec![right_cols],
            (false, true) => vec![left_rows],
            (false, false) => vec![left_rows, right_cols],
        };
        Self::from_parts(out_shape, out_storage)
    }
}
// __PART5__

impl NdArrayValue {
    /// Source `np.frombuffer(bytes).reshape(shape).view(dtype)` for equal-size
    /// dtype reinterpreting (used by `lax.bitcast_convert_type`).
    pub fn from_bytes(
        shape: Vec<usize>,
        dtype: DType,
        bytes: &[u8],
    ) -> Result<Self, NdArrayValueError> {
        check_supported(dtype)?;
        let size: usize = shape.iter().product();
        let mut reader = ByteReader { bytes, position: 0 };
        let storage = match dtype {
            DType::Bool => NdArrayStorage::Bool(
                (0..size)
                    .map(|_| Ok(reader.next_u8()? != 0))
                    .collect::<Result<_, NdArrayValueError>>()?,
            ),
            DType::Int8 => NdArrayStorage::I8(
                (0..size)
                    .map(|_| reader.next_u8().map(|value| value as i8))
                    .collect::<Result<_, _>>()?,
            ),
            DType::Int16 => NdArrayStorage::I16(
                (0..size)
                    .map(|_| reader.next_i16())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Int32 => NdArrayStorage::I32(
                (0..size)
                    .map(|_| reader.next_i32())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Int64 => NdArrayStorage::I64(
                (0..size)
                    .map(|_| reader.next_i64())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint8 => NdArrayStorage::U8(
                (0..size)
                    .map(|_| reader.next_u8())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint16 => NdArrayStorage::U16(
                (0..size)
                    .map(|_| reader.next_u16())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint32 => NdArrayStorage::U32(
                (0..size)
                    .map(|_| reader.next_u32())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint64 => NdArrayStorage::U64(
                (0..size)
                    .map(|_| reader.next_u64())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Float32 => NdArrayStorage::F32(
                (0..size)
                    .map(|_| reader.next_f32())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Float64 => NdArrayStorage::F64(
                (0..size)
                    .map(|_| reader.next_f64())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Complex64 => NdArrayStorage::C64(
                (0..size)
                    .map(|_| {
                        let re = reader.next_f32()?;
                        let im = reader.next_f32()?;
                        Ok(Complex32::new(re, im))
                    })
                    .collect::<Result<_, NdArrayValueError>>()?,
            ),
            DType::Complex128 => NdArrayStorage::C128(
                (0..size)
                    .map(|_| {
                        let re = reader.next_f64()?;
                        let im = reader.next_f64()?;
                        Ok(Complex64::new(re, im))
                    })
                    .collect::<Result<_, NdArrayValueError>>()?,
            ),
            other => return Err(NdArrayValueError::UnsupportedDtype(other)),
        };
        if reader.position != bytes.len() {
            return Err(NdArrayValueError::Message(format!(
                "buffer size must be a multiple of element size: {} bytes for {} elements",
                bytes.len(),
                size
            )));
        }
        Self::from_parts(shape, storage)
    }

    /// Source `np.pad(value, pads, mode='constant')` for a single fill value.
    pub fn pad(&self, pads: &[(usize, usize)], fill: &NdArrayScalar) -> Result<Self, NdArrayValueError> {
        if pads.len() != self.ndim() {
            return Err(NdArrayValueError::Message(format!(
                "pad widths must match the array rank: {} vs {}",
                pads.len(),
                self.ndim()
            )));
        }
        let fill = Self::scalar(*fill)?;
        let fill = fill.cast(self.dtype())?;
        let fill_values = storage_to_nums(fill.storage());
        let out_shape: Vec<usize> = self
            .shape
            .iter()
            .zip(pads.iter())
            .map(|(size, (before, after))| size + before + after)
            .collect();
        let mut out = ArrayD::from_elem(IxDyn(&out_shape), fill_values[0]);
        let slices: Vec<SliceInfoElem> = self
            .shape
            .iter()
            .zip(pads.iter())
            .map(|(size, (before, _))| SliceInfoElem::Slice {
                start: *before as isize,
                end: Some((*before + *size) as isize),
                step: 1,
            })
            .collect();
        out.slice_mut(&slices[..]).assign(&self.as_ndarray());
        Ok(Self::from_ndarray(out, self.dtype()))
    }

    /// Source basic slicing with `(start, stop)` ranges per dimension.
    pub fn slice_ranges(&self, ranges: &[(usize, usize)]) -> Result<Self, NdArrayValueError> {
        if ranges.len() != self.ndim() {
            return Err(NdArrayValueError::Message(format!(
                "slice ranges must match the array rank: {} vs {}",
                ranges.len(),
                self.ndim()
            )));
        }
        let mut out_shape = Vec::with_capacity(self.ndim());
        for (dim, (start, stop)) in ranges.iter().enumerate() {
            let size = self.shape[dim];
            if start > stop || *stop > size {
                return Err(NdArrayValueError::Message(format!(
                    "slice range {start}..{stop} is out of bounds for dimension {dim} of size {size}"
                )));
            }
            out_shape.push(stop - start);
        }
        let dtype = self.dtype();
        let array = self.as_ndarray();
        let sliced = array.slice_each_axis(|axis| {
            let (start, stop) = ranges[axis.axis.index()];
            Slice::new(start as isize, Some(stop as isize), 1)
        });
        Ok(Self::from_ndarray(sliced.to_owned(), dtype))
    }

    /// Source `np.flip(array, dims)`.
    pub fn flip(&self, dims: &[usize]) -> Result<Self, NdArrayValueError> {
        for dim in dims {
            if *dim >= self.ndim() {
                return Err(NdArrayValueError::AxisOutOfBounds {
                    axis: *dim,
                    ndim: self.ndim(),
                });
            }
        }
        let dtype = self.dtype();
        let mut array = self.as_ndarray();
        for dim in dims {
            array.invert_axis(Axis(*dim));
        }
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Source `lax.dynamic_update_slice` for host arrays.
    pub fn dynamic_update_slice(
        &self,
        update: &NdArrayValue,
        starts: &[usize],
    ) -> Result<Self, NdArrayValueError> {
        if starts.len() != self.ndim() || update.ndim() != self.ndim() {
            return Err(NdArrayValueError::Message(
                "dynamic_update_slice operands must have matching rank".to_owned(),
            ));
        }
        let update = update.cast(self.dtype())?;
        for dim in 0..self.ndim() {
            if starts[dim].saturating_add(update.shape()[dim]) > self.shape[dim] {
                return Err(NdArrayValueError::Message(format!(
                    "dynamic_update_slice update is out of bounds on dimension {dim}"
                )));
            }
        }
        let mut out = self.as_ndarray();
        let slices: Vec<SliceInfoElem> = starts
            .iter()
            .zip(update.shape().iter())
            .map(|(start, size)| SliceInfoElem::Slice {
                start: *start as isize,
                end: Some((*start + *size) as isize),
                step: 1,
            })
            .collect();
        out.slice_mut(&slices[..]).assign(&update.as_ndarray());
        Ok(Self::from_ndarray(out, self.dtype()))
    }

    /// Apply a scalar real function elementwise (`np.<ufunc>` reference math).
    ///
    /// Inputs must be floating point; values are computed in `f64` and cast
    /// back to the array dtype, matching the reference layer's accuracy goals.
    pub fn map_float(&self, operation: impl Fn(f64) -> f64) -> Result<Self, NdArrayValueError> {
        if self.dtype() != DType::Float32 && self.dtype() != DType::Float64 {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "map_float",
                dtype: self.dtype(),
            });
        }
        let dtype = self.dtype();
        let out = self
            .as_ndarray()
            .mapv(|value| Num::F(operation(num_to_f64(value))));
        Ok(Self::from_ndarray(out, dtype))
    }

    /// Apply a binary real function elementwise with NumPy broadcasting.
    pub fn zip_float(
        &self,
        other: &NdArrayValue,
        operation: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, NdArrayValueError> {
        let dtype = numpy_promote(self.dtype(), other.dtype())?;
        if dtype != DType::Float32 && dtype != DType::Float64 {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "zip_float",
                dtype,
            });
        }
        let shape = broadcast_shapes(&self.shape, &other.shape)?;
        let left = self.broadcast_cow(&shape)?;
        let right = other.broadcast_cow(&shape)?;
        let left = left.cast_cow(dtype)?;
        let right = right.cast_cow(dtype)?;
        let left_array = left.as_ndarray();
        let right_array = right.as_ndarray();
        let out = Zip::from(&left_array)
            .and(&right_array)
            .map_collect(|left, right| {
                Num::F(operation(num_to_f64(*left), num_to_f64(*right)))
            });
        Self::from_parts(
            shape,
            nums_to_storage(&out.iter().copied().collect::<Vec<_>>(), dtype),
        )
    }

    /// Source `np.arange(start, stop, step)` for integer dtypes.
    pub fn arange(start: i64, stop: i64, step: i64, dtype: DType) -> Result<Self, NdArrayValueError> {
        if step == 0 {
            return Err(NdArrayValueError::Message(
                "arange: step cannot be zero".to_owned(),
            ));
        }
        let mut values: Vec<Num> = Vec::new();
        let mut current = start;
        while (step > 0 && current < stop) || (step < 0 && current > stop) {
            values.push(Num::I(i128::from(current)));
            current += step;
        }
        let shape = vec![values.len()];
        Self::from_parts(shape, nums_to_storage(&values, dtype))
    }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> ByteReader<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], NdArrayValueError> {
        if self.position + N > self.bytes.len() {
            return Err(NdArrayValueError::Message(format!(
                "buffer is too small for a {N}-byte element at offset {}",
                self.position
            )));
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.bytes[self.position..self.position + N]);
        self.position += N;
        Ok(out)
    }

    fn next_u8(&mut self) -> Result<u8, NdArrayValueError> {
        Ok(self.take::<1>()?[0])
    }
    fn next_u16(&mut self) -> Result<u16, NdArrayValueError> {
        Ok(u16::from_le_bytes(self.take()?))
    }
    fn next_u32(&mut self) -> Result<u32, NdArrayValueError> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn next_u64(&mut self) -> Result<u64, NdArrayValueError> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn next_i16(&mut self) -> Result<i16, NdArrayValueError> {
        Ok(i16::from_le_bytes(self.take()?))
    }
    fn next_i32(&mut self) -> Result<i32, NdArrayValueError> {
        Ok(i32::from_le_bytes(self.take()?))
    }
    fn next_i64(&mut self) -> Result<i64, NdArrayValueError> {
        Ok(i64::from_le_bytes(self.take()?))
    }
    fn next_f32(&mut self) -> Result<f32, NdArrayValueError> {
        Ok(f32::from_le_bytes(self.take()?))
    }
    fn next_f64(&mut self) -> Result<f64, NdArrayValueError> {
        Ok(f64::from_le_bytes(self.take()?))
    }
}

/// Source `np.iinfo(dtype)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegerInfo {
    pub bits: u32,
    pub min: i128,
    pub max: i128,
}

/// Source `np.iinfo` for the supported integer dtypes.
pub fn integer_info(dtype: DType) -> Result<IntegerInfo, NdArrayValueError> {
    Ok(match dtype {
        DType::Bool => IntegerInfo {
            bits: 1,
            min: 0,
            max: 1,
        },
        DType::Int8 => IntegerInfo {
            bits: 8,
            min: -128,
            max: 127,
        },
        DType::Int16 => IntegerInfo {
            bits: 16,
            min: -32768,
            max: 32767,
        },
        DType::Int32 => IntegerInfo {
            bits: 32,
            min: -2147483648,
            max: 2147483647,
        },
        DType::Int64 => IntegerInfo {
            bits: 64,
            min: i64::MIN as i128,
            max: i64::MAX as i128,
        },
        DType::Uint8 => IntegerInfo {
            bits: 8,
            min: 0,
            max: 255,
        },
        DType::Uint16 => IntegerInfo {
            bits: 16,
            min: 0,
            max: 65535,
        },
        DType::Uint32 => IntegerInfo {
            bits: 32,
            min: 0,
            max: 4294967295,
        },
        DType::Uint64 => IntegerInfo {
            bits: 64,
            min: 0,
            max: u64::MAX as i128,
        },
        other => return Err(NdArrayValueError::UnsupportedDtype(other)),
    })
}

/// Provider for host-array values: shapes/dtypes for the translated
/// partial-evaluation and discharge layers.
pub struct HostValueProvider;

impl crate::_src::interpreters::partial_eval::PartialEvalValueProvider for HostValueProvider {
    fn typeof_val(
        &self,
        val: &CoreIrValue,
    ) -> Result<crate::_src::core::AbstractValueRef, crate::_src::core::CoreIrError> {
        let any = &**val as &dyn Any;
        if let Some(array) = any.downcast_ref::<NdArrayValue>() {
            return Ok(crate::_src::core::AbstractValueRef::new(
                crate::_src::core::ShapedArray::new(
                    array.shape().iter().map(|dim| BigInt::from(*dim)).collect(),
                    array.dtype(),
                    false,
                ),
            ));
        }
        Err(crate::_src::core::CoreIrError::Source(
            crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "host value provider received a non-host-array value",
            ),
        ))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        (&**val as &dyn Any).is::<NdArrayValue>()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

/// XLA total order for floats: `-inf < ... < 0 < ... < inf < NaN`, with
/// `-0.0 == 0.0` and all NaN payloads equal.
pub(crate) fn compare_float_total(left: f64, right: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (left.is_nan(), right.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if left == right {
                Ordering::Equal
            } else {
                left.partial_cmp(&right).unwrap_or(Ordering::Equal)
            }
        }
    }
}

/// Source sort comparator for one pair, covering complex lexicographic
/// ordering and the float total order.
pub(crate) fn num_compare(left: Num, right: Num) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (left, right) {
        (Num::I(a), Num::I(b)) => a.cmp(&b),
        (Num::U(a), Num::U(b)) => a.cmp(&b),
        (Num::I(a), Num::U(b)) => {
            if b > i128::MAX as u128 {
                Ordering::Less
            } else {
                a.cmp(&(b as i128))
            }
        }
        (Num::U(a), Num::I(b)) => {
            if a > i128::MAX as u128 {
                Ordering::Greater
            } else {
                (a as i128).cmp(&b)
            }
        }
        (Num::F(a), Num::F(b)) => compare_float_total(a, b),
        (Num::C(are, aim), Num::C(bre, bim)) => {
            compare_float_total(are, bre).then_with(|| compare_float_total(aim, bim))
        }
        (a, b) => compare_float_total(num_to_f64(a), num_to_f64(b)),
    }
}
