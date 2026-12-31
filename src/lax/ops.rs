use super::*;

/// Allocate an array of `shape` and `dtype` (`jax.lax.empty`, returning [`Array`]).
///
/// Legacy `CoreIrValue` callers continue to use [`empty`].
pub fn empty_array(shape: &[usize], dtype: DType) -> Array {
    or_panic(core_lax::empty(shape, dtype).and_then(Array::from_core))
}

/// Generate a range along `dimension` (`jax.lax.iota`, returning [`Array`]).
///
/// Legacy `CoreIrValue` callers continue to use [`iota`].
pub fn iota_array(dtype: DType, shape: &[usize], dimension: usize) -> Array {
    or_panic(core_lax::iota(dtype, shape, dimension).and_then(Array::from_core))
}

/// Reinterpret the underlying bits of `operand` as `new_dtype` (`jax.lax.bitcast_convert_type`).
pub fn bitcast_convert_type<A: NumpyOperand + ?Sized>(
    operand: &A,
    new_dtype: DType,
) -> A::Output {
    A::finish(operand.core_value().and_then(|v| {
        let params: JaxprParams = Arc::new(RwLock::new(
            [("new_dtype".to_owned(), Arc::new(new_dtype) as CoreIrValue)]
                .into_iter()
                .collect(),
        ));
        crate::_src::numpy::lax_numpy::apply(core_lax::bitcast_convert_type_p(), &[v], params)
    }))
}

/// Broadcast `operand` by prepending leading dimensions `sizes` (`jax.lax.broadcast`).
pub fn broadcast<A: NumpyOperand + ?Sized>(operand: &A, sizes: &[usize]) -> A::Output {
    A::finish(operand.core_value().and_then(|v| {
        let in_shape = crate::_src::numpy::lax_numpy::shape(&v)?;
        let mut target = Vec::with_capacity(sizes.len() + in_shape.len());
        target.extend_from_slice(sizes);
        target.extend_from_slice(&in_shape);
        let dims: Vec<usize> = (sizes.len()..target.len()).collect();
        core_lax::broadcast_in_dim(&v, &target, &dims)
    }))
}

/// Standard N-D convolution (`jax.lax.conv`), delegating to [`conv_general_dilated`].
pub fn conv<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
) -> A::Output {
    conv_general_dilated(lhs, rhs, window_strides, padding, None, None, None, 1, 1, None)
}

/// Batched matrix multiplication over leading batch axes (`jax.lax.batch_matmul`).
pub fn batch_matmul<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        let l_shape = crate::_src::numpy::lax_numpy::shape(&l)?;
        let r_shape = crate::_src::numpy::lax_numpy::shape(&r)?;
        if l_shape.len() != r_shape.len() || l_shape.len() < 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "batch_matmul requires equal-rank operands of rank >= 2, got {:?} and {:?}",
                    l_shape, r_shape
                ),
            )));
        }
        let n = l_shape.len();
        let batch: Vec<usize> = (0..n - 2).collect();
        let dims = ((vec![n - 1], vec![n - 2]), (batch.clone(), batch));
        core_lax::dot_general(&l, &r, &dims)
    })())
}

/// Transposed convolution (`jax.lax.conv_transpose`), delegating to [`core_conv::conv_general_dilated`].
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    strides: &[usize],
    padding: &PaddingSpec<'_>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    transpose_kernel: bool,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let mut r = rhs.core_value()?;
        let l_shape = crate::_src::numpy::lax_numpy::shape(&l)?;
        let r_shape = crate::_src::numpy::lax_numpy::shape(&r)?;
        let mut numbers = core_conv::conv_dimension_numbers(&l_shape, &r_shape, dimension_numbers)?;
        let spatial_rank = l_shape.len().saturating_sub(2);
        if strides.len() != spatial_rank {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "conv_transpose strides length {} must match spatial rank {spatial_rank}",
                    strides.len()
                ),
            )));
        }
        let rhs_dil: Vec<usize> = match rhs_dilation {
            Some(d) => d.to_vec(),
            None => vec![1usize; spatial_rank],
        };
        if rhs_dil.len() != spatial_rank {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "conv_transpose rhs_dilation length {} must match spatial rank {spatial_rank}",
                    rhs_dil.len()
                ),
            )));
        }
        let rhs_spatial: Vec<usize> = numbers.rhs_spec[2..].iter().map(|&ax| r_shape[ax]).collect();
        let explicit_pads: Vec<(isize, isize)> = match padding {
            PaddingSpec::Explicit(pairs) => pairs.to_vec(),
            PaddingSpec::Type(kind) => (0..spatial_rank)
                .map(|i| {
                    let k = ((rhs_spatial[i].saturating_sub(1)) * rhs_dil[i] + 1) as isize;
                    let s = strides[i] as isize;
                    match kind {
                        PaddingType::Same | PaddingType::SameLower => {
                            let pad_len = k + s - 2;
                            let pad_a = if s > k - 1 {
                                k - 1
                            } else if matches!(kind, PaddingType::SameLower) {
                                pad_len / 2
                            } else {
                                (pad_len + 1) / 2
                            };
                            (pad_a, pad_len - pad_a)
                        }
                        PaddingType::Valid => {
                            let pad_len = k + s - 2 + (k - s).max(0);
                            let pad_a = k - 1;
                            (pad_a, pad_len - pad_a)
                        }
                    }
                })
                .collect(),
        };
        if transpose_kernel {
            r = core_lax::rev(&r, &numbers.rhs_spec[2..])?;
            numbers.rhs_spec.swap(0, 1);
        }
        let unit_strides = vec![1usize; spatial_rank];
        core_conv::conv_general_dilated(
            &l,
            &r,
            &unit_strides,
            &PaddingSpec::Explicit(&explicit_pads),
            Some(strides),
            Some(&rhs_dil),
            Some(&ConvDimensionNumbersSpec::Permutations(&numbers)),
            1,
            1,
            None,
        )
    })())
}

fn scatter_extrema_core(
    operand: &CoreIrValue,
    scatter_indices: &CoreIrValue,
    updates: &CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
    is_min: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let op_shape = crate::_src::numpy::lax_numpy::shape(operand)?;
    let idx_shape = crate::_src::numpy::lax_numpy::shape(scatter_indices)?;
    let upd_shape = crate::_src::numpy::lax_numpy::shape(updates)?;
    if idx_shape.is_empty() {
        return core_lax::scatter(operand, scatter_indices, updates, dimension_numbers, mode);
    }
    let idx_space_rank = idx_shape.len() - 1;
    let k = idx_shape[idx_space_rank];
    let n: usize = idx_shape[..idx_space_rank].iter().product();
    if n == 0 {
        return core_lax::scatter(operand, scatter_indices, updates, dimension_numbers, mode);
    }
    let op_rank = op_shape.len();
    let window_dims: Vec<usize> = (0..op_rank)
        .filter(|d| !dimension_numbers.inserted_window_dims.contains(d))
        .collect();
    let window_extents: Vec<usize> = window_dims.iter().map(|&d| op_shape[d]).collect();
    let w = window_extents.len();

    let mut is_window = vec![false; upd_shape.len()];
    for &pos in &dimension_numbers.update_window_dims {
        if pos >= upd_shape.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "scatter update_window_dims out of range",
            )));
        }
        is_window[pos] = true;
    }
    let mut perm: Vec<usize> = (0..upd_shape.len()).filter(|&p| !is_window[p]).collect();
    perm.extend((0..upd_shape.len()).filter(|&p| is_window[p]));
    let aligned_upd = if perm.iter().enumerate().all(|(i, &p)| i == p) {
        updates.clone()
    } else {
        core_lax::transpose(updates, &perm)?
    };
    let flat_idx = core_lax::reshape(scatter_indices, &[n as isize, k as isize])?;
    let mut flat_upd_shape: Vec<isize> = Vec::with_capacity(1 + w);
    flat_upd_shape.push(n as isize);
    flat_upd_shape.extend(window_extents.iter().map(|&d| d as isize));
    let flat_upd = core_lax::reshape(&aligned_upd, &flat_upd_shape)?;

    let offset_dims: Vec<usize> = (1..1 + w).collect();
    let gather_dnums = GatherDimensionNumbers {
        offset_dims: offset_dims.clone(),
        collapsed_slice_dims: dimension_numbers.inserted_window_dims.clone(),
        start_index_map: dimension_numbers.scatter_dims_to_operand_dims.clone(),
        operand_batching_dims: dimension_numbers.operand_batching_dims.clone(),
        start_indices_batching_dims: dimension_numbers.scatter_indices_batching_dims.clone(),
    };
    let scatter_dnums = ScatterDimensionNumbers {
        update_window_dims: offset_dims,
        inserted_window_dims: dimension_numbers.inserted_window_dims.clone(),
        scatter_dims_to_operand_dims: dimension_numbers.scatter_dims_to_operand_dims.clone(),
        operand_batching_dims: dimension_numbers.operand_batching_dims.clone(),
        scatter_indices_batching_dims: dimension_numbers.scatter_indices_batching_dims.clone(),
    };
    let slice_sizes: Vec<usize> = (0..op_rank)
        .map(|d| {
            if dimension_numbers.inserted_window_dims.contains(&d) {
                1
            } else {
                op_shape[d]
            }
        })
        .collect();
    let gather_mode = match mode {
        GatherScatterMode::Drop => GatherScatterMode::Fill,
        other => other,
    };

    let mut upd_starts = vec![0usize; 1 + w];
    let mut upd_limits = Vec::with_capacity(1 + w);
    upd_limits.push(1);
    upd_limits.extend_from_slice(&window_extents);

    let mut acc = operand.clone();
    for i in 0..n {
        let idx_i = core_lax::slice(&flat_idx, &[i, 0], &[i + 1, k], None)?;
        upd_starts[0] = i;
        upd_limits[0] = i + 1;
        let upd_i = core_lax::slice(&flat_upd, &upd_starts, &upd_limits, None)?;
        let cur = core_lax::gather(&acc, &idx_i, gather_dnums.clone(), &slice_sizes, gather_mode)?;
        let combined = if is_min {
            core_lax::min(&cur, &upd_i)?
        } else {
            core_lax::max(&cur, &upd_i)?
        };
        acc = core_lax::scatter(&acc, &idx_i, &combined, &scatter_dnums, mode)?;
    }
    Ok(acc)
}

/// Scatter-min update (`jax.lax.scatter_min`).
pub fn scatter_min<
    A: NumpyOperand + ?Sized,
    I: NumpyOperand + ?Sized,
    U: NumpyOperand + ?Sized,
>(
    operand: &A,
    scatter_indices: &I,
    updates: &U,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let idx = scatter_indices.core_value()?;
        let upd = updates.core_value()?;
        scatter_extrema_core(&op, &idx, &upd, dimension_numbers, mode, true)
    })())
}

/// Scatter-max update (`jax.lax.scatter_max`).
pub fn scatter_max<
    A: NumpyOperand + ?Sized,
    I: NumpyOperand + ?Sized,
    U: NumpyOperand + ?Sized,
>(
    operand: &A,
    scatter_indices: &I,
    updates: &U,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let idx = scatter_indices.core_value()?;
        let upd = updates.core_value()?;
        scatter_extrema_core(&op, &idx, &upd, dimension_numbers, mode, false)
    })())
}

/// Reducer accepted by [`reduce`]: `&ReduceComputation`, `lax_reference::ReduceComputation`,
/// or any binary `Fn(&Array, &Array) -> Array` closure.
pub trait LaxReducer {
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError>;
}

fn validate_reduce_dims(rank: usize, dimensions: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    let mut seen = vec![false; rank];
    let mut dims = Vec::with_capacity(dimensions.len());
    for &d in dimensions {
        if d >= rank {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("reduce axis {d} is out of bounds for rank {rank}"),
            )));
        }
        if seen[d] {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("duplicate reduce axis {d}"),
            )));
        }
        seen[d] = true;
        dims.push(d);
    }
    dims.sort_unstable();
    Ok(dims)
}

impl LaxReducer for &ReduceComputation {
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        let shape = crate::_src::numpy::lax_numpy::shape(operand)?;
        let dims = validate_reduce_dims(shape.len(), dimensions)?;
        let out_shape: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (!dims.contains(&i)).then_some(s))
            .collect();
        if dims.iter().any(|&d| shape[d] == 0) {
            return core_lax::broadcast_in_dim(init_value, &out_shape, &[]);
        }
        match self {
            ReduceComputation::Add => {
                let reduced = if dims.is_empty() {
                    operand.clone()
                } else {
                    core_lax::reduce_sum(operand, &dims)?
                };
                core_lax::add(&reduced, init_value)
            }
            ReduceComputation::Max => {
                let reduced = if dims.is_empty() {
                    operand.clone()
                } else {
                    core_lax::reduce_max(operand, &dims)?
                };
                core_lax::max(&reduced, init_value)
            }
            ReduceComputation::Min => {
                let reduced = if dims.is_empty() {
                    operand.clone()
                } else {
                    core_lax::reduce_min(operand, &dims)?
                };
                core_lax::min(&reduced, init_value)
            }
            ReduceComputation::Generic(_) => {
                if dims.is_empty() {
                    let window_dims = vec![1usize; shape.len()];
                    let strides = vec![1usize; shape.len()];
                    let pads = vec![(0isize, 0isize); shape.len()];
                    let out = core_win::reduce_window(
                        std::slice::from_ref(operand),
                        std::slice::from_ref(init_value),
                        self,
                        &window_dims,
                        Some(&strides),
                        &PaddingSpec::Explicit(&pads),
                        None,
                        None,
                    )?;
                    return single_result(out, "reduce");
                }
                let window_dims: Vec<usize> = (0..shape.len())
                    .map(|i| if dims.contains(&i) { shape[i] } else { 1 })
                    .collect();
                let strides = vec![1usize; shape.len()];
                let pads = vec![(0isize, 0isize); shape.len()];
                let out = core_win::reduce_window(
                    std::slice::from_ref(operand),
                    std::slice::from_ref(init_value),
                    self,
                    &window_dims,
                    Some(&strides),
                    &PaddingSpec::Explicit(&pads),
                    None,
                    None,
                )?;
                let reduced = single_result(out, "reduce")?;
                core_lax::squeeze(&reduced, &dims)
            }
        }
    }
}

impl LaxReducer for core_ref::ReduceComputation {
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        let shape = crate::_src::numpy::lax_numpy::shape(operand)?;
        let dims = validate_reduce_dims(shape.len(), dimensions)?;
        let out_shape: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (!dims.contains(&i)).then_some(s))
            .collect();
        if dims.iter().any(|&d| shape[d] == 0) {
            return core_lax::broadcast_in_dim(init_value, &out_shape, &[]);
        }
        let op = match self {
            core_ref::ReduceComputation::Add => {
                let r = if dims.is_empty() { operand.clone() } else { core_lax::reduce_sum(operand, &dims)? };
                core_lax::add(&r, init_value)?
            }
            core_ref::ReduceComputation::Mul => {
                let r = if dims.is_empty() { operand.clone() } else { core_lax::reduce_prod(operand, &dims)? };
                core_lax::mul(&r, init_value)?
            }
            core_ref::ReduceComputation::Max => {
                let r = if dims.is_empty() { operand.clone() } else { core_lax::reduce_max(operand, &dims)? };
                core_lax::max(&r, init_value)?
            }
            core_ref::ReduceComputation::Min => {
                let r = if dims.is_empty() { operand.clone() } else { core_lax::reduce_min(operand, &dims)? };
                core_lax::min(&r, init_value)?
            }
            core_ref::ReduceComputation::And => {
                let r = if dims.is_empty() { operand.clone() } else { core_lax::reduce_and(operand, &dims)? };
                core_lax::bitwise_and(&r, init_value)?
            }
            core_ref::ReduceComputation::Or => {
                let r = if dims.is_empty() { operand.clone() } else { core_lax::reduce_or(operand, &dims)? };
                core_lax::bitwise_or(&r, init_value)?
            }
            core_ref::ReduceComputation::Xor => {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "reduce:xor is not supported",
                )));
            }
        };
        Ok(op)
    }
}

impl<F> LaxReducer for F
where
    F: Fn(&Array, &Array) -> Array,
{
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        let shape = crate::_src::numpy::lax_numpy::shape(operand)?;
        let dims = validate_reduce_dims(shape.len(), dimensions)?;
        let out_shape: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (!dims.contains(&i)).then_some(s))
            .collect();
        let mut acc = Array::from_core(core_lax::broadcast_in_dim(init_value, &out_shape, &[])?)?;
        if dims.is_empty() {
            let op_arr = Array::from_core(operand.clone())?;
            return self(&acc, &op_arr).to_core();
        }
        let red_extents: Vec<usize> = dims.iter().map(|&d| shape[d]).collect();
        let total: usize = red_extents.iter().product();
        if total == 0 {
            return acc.to_core();
        }
        let mut starts = vec![0usize; shape.len()];
        let mut limits = shape.clone();
        for flat in 0..total {
            let mut rem = flat;
            for idx in (0..dims.len()).rev() {
                let ext = red_extents[idx];
                let coord = rem % ext;
                rem /= ext;
                let axis = dims[idx];
                starts[axis] = coord;
                limits[axis] = coord + 1;
            }
            let sliced = core_lax::slice(operand, &starts, &limits, None)?;
            let elem = Array::from_core(core_lax::squeeze(&sliced, &dims)?)?;
            acc = self(&acc, &elem);
        }
        acc.to_core()
    }
}

/// Reduce `operand` along `dimensions` with initial scalar `init_value` (`jax.lax.reduce`).
pub fn reduce<A: NumpyOperand + ?Sized, I: NumpyOperand + ?Sized, R: LaxReducer>(
    operand: &A,
    init_value: &I,
    computation: R,
    dimensions: &[usize],
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let init = init_value.core_value()?;
        computation.apply_reduce(&op, &init, dimensions)
    })())
}

/// Elementwise reciprocal square root `1 / sqrt(x)`.
pub fn rsqrt<A: NumpyOperand + ?Sized>(operand: &A) -> A::Output {
    A::finish(
        operand
            .core_value()
            .and_then(|v| core_lax::sqrt(&v).and_then(|s| core_lax::reciprocal(&s))),
    )
}

pub fn select<P: NumpyOperand + ?Sized, T: NumpyOperand + ?Sized, F: NumpyOperand + ?Sized>(
    pred: &P,
    on_true: &T,
    on_false: &F,
) -> T::Output {
    T::finish((|| {
        let p = pred.core_value()?;
        let t = on_true.core_value()?;
        let f = on_false.core_value()?;
        core_lax::select(&p, &t, &f)
    })())
}

pub fn clamp<Min: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized, Max: NumpyOperand + ?Sized>(
    min: &Min,
    operand: &X,
    max: &Max,
) -> X::Output {
    X::finish((|| {
        let lo = min.core_value()?;
        let x = operand.core_value()?;
        let hi = max.core_value()?;
        core_lax::clamp(&lo, &x, &hi)
    })())
}

pub fn pad<A: NumpyOperand + ?Sized, P: NumpyOperand + ?Sized>(
    operand: &A,
    padding_value: &P,
    padding_config: &[(isize, isize, isize)],
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let val = padding_value.core_value()?;
        core_lax::pad(&op, &val, padding_config)
    })())
}

pub fn slice_in_dim<A: NumpyOperand + ?Sized>(
    operand: &A,
    start_index: Option<isize>,
    limit_index: Option<isize>,
    stride: Option<usize>,
    axis: isize,
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let shape = crate::_src::numpy::lax_numpy::shape(&op)?;
        let rank = shape.len();
        let resolved = if axis < 0 { axis + rank as isize } else { axis };
        if resolved < 0 || resolved >= rank as isize {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("axis {axis} is out of bounds for array of dimension {rank}"),
            )));
        }
        let ax = resolved as usize;
        let dim = shape[ax] as isize;
        let norm = |idx: isize| (if idx < 0 { idx + dim } else { idx }).clamp(0, dim) as usize;
        let start = norm(start_index.unwrap_or(0));
        let limit = norm(limit_index.unwrap_or(dim)).max(start);
        let mut starts = vec![0usize; rank];
        starts[ax] = start;
        let mut limits = shape;
        limits[ax] = limit;
        let strides = stride.map(|s| {
            let mut st = vec![1usize; rank];
            st[ax] = s;
            st
        });
        core_lax::slice(&op, &starts, &limits, strides.as_deref())
    })())
}

/// Scalar index accepted by [`dynamic_slice`] and [`dynamic_update_slice`].
pub trait DynamicIndex {
    fn index_core_value(&self) -> Result<CoreIrValue, CoreIrError>;
}

impl<T: NumpyOperand + ?Sized> DynamicIndex for T {
    fn index_core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        self.core_value()
    }
}

impl DynamicIndex for isize {
    fn index_core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        // Source `_dynamic_slice_indices`: a Python int index uses the canonical
        // default int dtype (`dtypes.scalar_type_to_dtype`), so x64 decides
        // int32 vs int64 and an out-of-range value is an OverflowError.
        let value = *self as i64;
        let dtype = crate::_src::dtypes::scalar_type_to_dtype(
            &crate::_src::abstract_arrays::dtype_config(),
            crate::_src::dtypes::NdArrayScalarType::Int,
            Some(&num_bigint::BigInt::from(value)),
        )
        .map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::OverflowError,
                error.to_string(),
            ))
        })?;
        match dtype {
            DType::Int32 => crate::_src::numpy::lax_numpy::scalar_i32_val(value as i32),
            _ => crate::_src::numpy::lax_numpy::scalar_i64(value),
        }
    }
}

pub(super) fn single_result(mut out: Vec<CoreIrValue>, name: &str) -> Result<CoreIrValue, CoreIrError> {
    if out.len() != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("{name} returned {} results", out.len()),
        )));
    }
    Ok(out.pop().expect("checked single result"))
}

pub fn dynamic_slice<A: NumpyOperand + ?Sized, I: DynamicIndex>(
    operand: &A,
    start_indices: &[I],
    slice_sizes: &[usize],
) -> A::Output {
    A::finish((|| {
        let mut args = Vec::with_capacity(1 + start_indices.len());
        args.push(operand.core_value()?);
        for idx in start_indices {
            args.push(idx.index_core_value()?);
        }
        let params: JaxprParams = Arc::new(RwLock::new(
            [("slice_sizes".to_owned(), core_lax::usizes(slice_sizes))]
                .into_iter()
                .collect(),
        ));
        crate::_src::numpy::lax_numpy::apply(core_lax::dynamic_slice_p(), &args, params)
    })())
}

pub fn dynamic_update_slice<
    A: NumpyOperand + ?Sized,
    U: NumpyOperand + ?Sized,
    I: DynamicIndex,
>(
    operand: &A,
    update: &U,
    start_indices: &[I],
) -> A::Output {
    A::finish((|| {
        let mut args = Vec::with_capacity(2 + start_indices.len());
        args.push(operand.core_value()?);
        args.push(update.core_value()?);
        for idx in start_indices {
            args.push(idx.index_core_value()?);
        }
        crate::_src::numpy::lax_numpy::apply(
            core_lax::dynamic_update_slice_p(),
            &args,
            JaxprParams::default(),
        )
    })())
}

pub fn dot<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    dimension_numbers: Option<&DotDimensionNumbers>,
) -> A::Output {
    A::finish(lhs.core_value().and_then(|l| {
        rhs.core_value()
            .and_then(|r| core_lax::dot(&l, &r, dimension_numbers))
    }))
}

pub fn dot_general<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    dimension_numbers: &DotDimensionNumbers,
) -> A::Output {
    A::finish(lhs.core_value().and_then(|l| {
        rhs.core_value()
            .and_then(|r| core_lax::dot_general(&l, &r, dimension_numbers))
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    feature_group_count: usize,
    batch_group_count: usize,
    preferred_element_type: Option<DType>,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        core_conv::conv_general_dilated(
            &l,
            &r,
            window_strides,
            padding,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
            feature_group_count,
            batch_group_count,
            preferred_element_type,
        )
    })())
}

#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated_patches<A: NumpyOperand + ?Sized>(
    lhs: &A,
    filter_shape: &[usize],
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    precision: Option<&PrecisionLike>,
    preferred_element_type: Option<DType>,
) -> A::Output {
    A::finish(lhs.core_value().and_then(|l| {
        core_other::conv_general_dilated_patches(
            &l,
            filter_shape,
            window_strides,
            padding,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
            precision,
            preferred_element_type,
        )
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated_local<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    filter_shape: &[usize],
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    precision: Option<&PrecisionLike>,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        core_other::conv_general_dilated_local(
            &l,
            &r,
            window_strides,
            padding,
            filter_shape,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
            precision,
        )
    })())
}

pub fn scaled_dot<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    lhs_scale: Option<&A>,
    rhs_scale: Option<&B>,
    dimension_numbers: Option<&DotDimensionNumbers>,
    preferred_element_type: Option<DType>,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        let ls = lhs_scale.map(NumpyOperand::core_value).transpose()?;
        let rs = rhs_scale.map(NumpyOperand::core_value).transpose()?;
        core_scaled_dot::scaled_dot(
            &l,
            &r,
            ls.as_ref(),
            rs.as_ref(),
            dimension_numbers,
            preferred_element_type,
        )
    })())
}

pub fn gather<A: NumpyOperand + ?Sized, I: NumpyOperand + ?Sized>(
    operand: &A,
    start_indices: &I,
    dimension_numbers: GatherDimensionNumbers,
    slice_sizes: &[usize],
    mode: GatherScatterMode,
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let idx = start_indices.core_value()?;
        core_lax::gather(&op, &idx, dimension_numbers, slice_sizes, mode)
    })())
}

pub fn concatenate<A: NumpyOperand>(operands: &[A], dimension: usize) -> A::Output {
    A::finish(
        operands
            .iter()
            .map(NumpyOperand::core_value)
            .collect::<Result<Vec<_>, _>>()
            .and_then(|ops| core_lax::concatenate(&ops, dimension)),
    )
}

/// Identity in the primal pass whose derivative is zero.
pub fn stop_gradient<A: NumpyOperand + ?Sized>(operand: &A) -> A::Output {
    A::finish(operand.core_value().and_then(|v| {
        crate::_src::numpy::lax_numpy::apply(
            crate::_src::ad_util::stop_gradient_prim(),
            &[v],
            JaxprParams::default(),
        )
    }))
}

