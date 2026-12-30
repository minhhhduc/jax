use super::*;
use crate::_src::{linalg_adapter, ndarray_host};

// ---------------------------------------------------------------------------
// Contraction (`opt_einsum` -> `ndarray-einsum`)
// ---------------------------------------------------------------------------

/// Source `dot_general` for float32/float64/complex64/complex128 operands.
///
/// Integer operands are computed in `float64` and cast back, matching the
/// reference layer's accuracy goals; complex 2D and batched matmuls use `faer`
/// directly and general complex contractions fall back to `ndarray-einsum`.
/// `((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch))`.
pub type DotDimensionNumbers = ((Vec<usize>, Vec<usize>), (Vec<usize>, Vec<usize>));

fn matmul_c32(a: &[Complex32], m: usize, k: usize, b: &[Complex32], n: usize) -> Vec<Complex32> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![Complex32::new(0.0, 0.0); m * n];
    }
    crate::_src::linalg_adapter::matmul_c32(a, m, k, b, n)
}

fn matmul_c64(a: &[Complex64], m: usize, k: usize, b: &[Complex64], n: usize) -> Vec<Complex64> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![Complex64::new(0.0, 0.0); m * n];
    }
    crate::_src::linalg_adapter::matmul_c64(a, m, k, b, n)
}

fn dot_general_complex(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
    let lhs_cast = if lhs.dtype() == dtype {
        None
    } else {
        Some(lhs.cast(dtype)?)
    };
    let rhs_cast = if rhs.dtype() == dtype {
        None
    } else {
        Some(rhs.cast(dtype)?)
    };
    let lhs = lhs_cast.as_ref().unwrap_or(lhs);
    let rhs = rhs_cast.as_ref().unwrap_or(rhs);

    let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) = dimension_numbers;
    // Fast-path standard 2D matmul via faer.
    if lhs_batch.is_empty()
        && rhs_batch.is_empty()
        && lhs.ndim() == 2
        && rhs.ndim() == 2
        && lhs_contract.as_slice() == [1]
        && rhs_contract.as_slice() == [0]
        && lhs.shape()[1] == rhs.shape()[0]
    {
        let (m, k) = (lhs.shape()[0], lhs.shape()[1]);
        let n = rhs.shape()[1];
        let storage = match (lhs.storage(), rhs.storage()) {
            (NdArrayStorage::C64(la), NdArrayStorage::C64(rb)) => {
                NdArrayStorage::C64(matmul_c32(la, m, k, rb, n))
            }
            (NdArrayStorage::C128(la), NdArrayStorage::C128(rb)) => {
                NdArrayStorage::C128(matmul_c64(la, m, k, rb, n))
            }
            _ => unreachable!("operands promoted to matching complex dtype"),
        };
        return NdArrayValue::from_storage(vec![m, n], storage);
    }

    // Fast-path 3D and general N-D batched matmul via faer.
    let b_rank = lhs_batch.len();
    if b_rank >= 1
        && b_rank == rhs_batch.len()
        && lhs.ndim() == b_rank + 2
        && rhs.ndim() == b_rank + 2
        && lhs_contract.as_slice() == [b_rank + 1]
        && rhs_contract.as_slice() == [b_rank]
        && (0..b_rank).all(|i| {
            lhs_batch[i] == i && rhs_batch[i] == i && lhs.shape()[i] == rhs.shape()[i]
        })
        && lhs.shape()[b_rank + 1] == rhs.shape()[b_rank]
    {
        let batch_count: usize = lhs.shape()[..b_rank].iter().product();
        let (m, k) = (lhs.shape()[b_rank], lhs.shape()[b_rank + 1]);
        let n = rhs.shape()[b_rank + 1];
        let mut out_shape = lhs.shape()[..b_rank].to_vec();
        out_shape.push(m);
        out_shape.push(n);
        let storage = match (lhs.storage(), rhs.storage()) {
            (NdArrayStorage::C64(la), NdArrayStorage::C64(rb)) => {
                let mut out = Vec::with_capacity(batch_count * m * n);
                for bi in 0..batch_count {
                    out.extend_from_slice(&matmul_c32(
                        &la[bi * m * k..(bi + 1) * m * k],
                        m,
                        k,
                        &rb[bi * k * n..(bi + 1) * k * n],
                        n,
                    ));
                }
                NdArrayStorage::C64(out)
            }
            (NdArrayStorage::C128(la), NdArrayStorage::C128(rb)) => {
                let mut out = Vec::with_capacity(batch_count * m * n);
                for bi in 0..batch_count {
                    out.extend_from_slice(&matmul_c64(
                        &la[bi * m * k..(bi + 1) * m * k],
                        m,
                        k,
                        &rb[bi * k * n..(bi + 1) * k * n],
                        n,
                    ));
                }
                NdArrayStorage::C128(out)
            }
            _ => unreachable!("operands promoted to matching complex dtype"),
        };
        return NdArrayValue::from_storage(out_shape, storage);
    }

    // General complex contraction via ndarray-einsum.
    let subscripts = build_dot_general_subscripts(lhs.ndim(), rhs.ndim(), dimension_numbers)?;
    match (lhs.storage(), rhs.storage()) {
        (NdArrayStorage::C64(la), NdArrayStorage::C64(rb)) => {
            let l_arr = ArrayD::from_shape_vec(ndarray::IxDyn(lhs.shape()), la.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let r_arr = ArrayD::from_shape_vec(ndarray::IxDyn(rhs.shape()), rb.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let result = einsum(&subscripts, &[&l_arr, &r_arr]).map_err(|error| {
                NdArrayValueError::Message(format!("dot_general einsum failed: {error:?}"))
            })?;
            let shape = result.shape().to_vec();
            let values: Vec<Complex32> = result.iter().copied().collect();
            NdArrayValue::from_storage(shape, NdArrayStorage::C64(values))
        }
        (NdArrayStorage::C128(la), NdArrayStorage::C128(rb)) => {
            let l_arr = ArrayD::from_shape_vec(ndarray::IxDyn(lhs.shape()), la.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let r_arr = ArrayD::from_shape_vec(ndarray::IxDyn(rhs.shape()), rb.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let result = einsum(&subscripts, &[&l_arr, &r_arr]).map_err(|error| {
                NdArrayValueError::Message(format!("dot_general einsum failed: {error:?}"))
            })?;
            let shape = result.shape().to_vec();
            let values: Vec<Complex64> = result.iter().copied().collect();
            NdArrayValue::from_storage(shape, NdArrayStorage::C128(values))
        }
        _ => unreachable!("operands promoted to matching complex dtype"),
    }
}

fn build_dot_general_subscripts(
    lhs_ndim: usize,
    rhs_ndim: usize,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<String, NdArrayValueError> {
    let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) = dimension_numbers;
    let mut labels: Vec<char> = ('a'..='z').collect();
    labels.extend('A'..='Z');
    if labels.len() < lhs_ndim + rhs_ndim {
        return Err(NdArrayValueError::Message(
            "dot_general: too many dimensions for einsum labels".to_owned(),
        ));
    }
    let mut counter = 0usize;
    let mut next = || {
        let label = labels[counter];
        counter += 1;
        label
    };
    let mut lhs_labels: Vec<char> = vec![' '; lhs_ndim];
    let mut rhs_labels: Vec<char> = vec![' '; rhs_ndim];
    let mut batch_labels = Vec::with_capacity(lhs_batch.len());
    for (left_dim, right_dim) in lhs_batch.iter().zip(rhs_batch.iter()) {
        let label = next();
        batch_labels.push(label);
        lhs_labels[*left_dim] = label;
        rhs_labels[*right_dim] = label;
    }
    for (left_dim, right_dim) in lhs_contract.iter().zip(rhs_contract.iter()) {
        let label = next();
        lhs_labels[*left_dim] = label;
        rhs_labels[*right_dim] = label;
    }
    let mut lhs_free = Vec::new();
    for label in lhs_labels.iter_mut() {
        if *label == ' ' {
            let fresh = next();
            *label = fresh;
            lhs_free.push(fresh);
        }
    }
    let mut rhs_free = Vec::new();
    for label in rhs_labels.iter_mut() {
        if *label == ' ' {
            let fresh = next();
            *label = fresh;
            rhs_free.push(fresh);
        }
    }
    let output: Vec<char> = batch_labels
        .iter()
        .chain(lhs_free.iter())
        .chain(rhs_free.iter())
        .copied()
        .collect();
    let lhs_index = lhs_labels.iter().collect::<String>();
    let rhs_index = rhs_labels.iter().collect::<String>();
    let out_index: String = output.iter().collect();
    Ok(format!("{lhs_index},{rhs_index}->{out_index}"))
}

pub fn dot_general(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<NdArrayValue, NdArrayValueError> {
    if matches!(lhs.dtype(), DType::Complex64 | DType::Complex128)
        || matches!(rhs.dtype(), DType::Complex64 | DType::Complex128)
    {
        return dot_general_complex(lhs, rhs, dimension_numbers);
    }
    let (contract, batch) = dimension_numbers;
    let (lhs_contract, rhs_contract) = contract;
    let (lhs_batch, rhs_batch) = batch;
    // Fast-path standard 2D matmul and 3D batched matmul via faer/gemm.
    let to_f64_slice = |arr: &NdArrayValue| -> Vec<f64> {
        match arr.storage() {
            NdArrayStorage::F64(v) => v.clone(),
            NdArrayStorage::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            _ => storage_nums(arr.storage())
                .into_iter()
                .map(ndarray_host::num_to_f64)
                .collect(),
        }
    };
    let finish_f64 = |out: Vec<f64>, shape: Vec<usize>| -> Result<NdArrayValue, NdArrayValueError> {
        let dtype = ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
        let storage = match dtype {
            DType::Float64 => NdArrayStorage::F64(out),
            DType::Float32 => NdArrayStorage::F32(out.into_iter().map(|v| v as f32).collect()),
            other => {
                let nums: Vec<Num> = out.into_iter().map(Num::F).collect();
                numeric_storage(&nums, other)
            }
        };
        NdArrayValue::from_storage(shape, storage)
    };
    if lhs_batch.is_empty()
        && rhs_batch.is_empty()
        && lhs.ndim() == 2
        && rhs.ndim() == 2
        && lhs_contract.as_slice() == [1]
        && rhs_contract.as_slice() == [0]
    {
        let (m, k) = (lhs.shape()[0], lhs.shape()[1]);
        let n = rhs.shape()[1];
        if let (NdArrayStorage::F32(la), NdArrayStorage::F32(rb)) = (lhs.storage(), rhs.storage()) {
            let out = linalg_adapter::matmul_f32(la, m, k, rb, n);
            return NdArrayValue::from_storage(vec![m, n], NdArrayStorage::F32(out));
        }
        let a = to_f64_slice(lhs);
        let b = to_f64_slice(rhs);
        let out = linalg_adapter::matmul(&a, m, k, &b, n);
        return finish_f64(out, vec![m, n]);
    }
    if lhs.ndim() == 3
        && rhs.ndim() == 3
        && lhs_batch.as_slice() == [0]
        && rhs_batch.as_slice() == [0]
        && lhs_contract.as_slice() == [2]
        && rhs_contract.as_slice() == [1]
        && lhs.shape()[0] == rhs.shape()[0]
    {
        let (bs, m, k) = (lhs.shape()[0], lhs.shape()[1], lhs.shape()[2]);
        let n = rhs.shape()[2];
        if let (NdArrayStorage::F32(la), NdArrayStorage::F32(rb)) = (lhs.storage(), rhs.storage()) {
            let mut out = Vec::with_capacity(bs * m * n);
            for bi in 0..bs {
                out.extend_from_slice(&linalg_adapter::matmul_f32(
                    &la[bi * m * k..(bi + 1) * m * k],
                    m,
                    k,
                    &rb[bi * k * n..(bi + 1) * k * n],
                    n,
                ));
            }
            return NdArrayValue::from_storage(vec![bs, m, n], NdArrayStorage::F32(out));
        }
        let a = to_f64_slice(lhs);
        let b = to_f64_slice(rhs);
        let mut out = Vec::with_capacity(bs * m * n);
        for bi in 0..bs {
            let la = &a[bi * m * k..(bi + 1) * m * k];
            let rb = &b[bi * k * n..(bi + 1) * k * n];
            out.extend_from_slice(&linalg_adapter::matmul(la, m, k, rb, n));
        }
        return finish_f64(out, vec![bs, m, n]);
    }
    let subscripts = build_dot_general_subscripts(lhs.ndim(), rhs.ndim(), dimension_numbers)?;
    let lhs_array = host_to_arrayd(lhs)?;
    let rhs_array = host_to_arrayd(rhs)?;
    let result = einsum(&subscripts, &[&lhs_array, &rhs_array]).map_err(|error| {
        NdArrayValueError::Message(format!("dot_general einsum failed: {error:?}"))
    })?;
    let dtype = ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
    arrayd_to_host(&result, dtype)
}

fn host_to_arrayd(value: &NdArrayValue) -> Result<ArrayD<f64>, NdArrayValueError> {
    let values: Vec<f64> = storage_nums(value.storage())
        .into_iter()
        .map(ndarray_host::num_to_f64)
        .collect();
    ArrayD::from_shape_vec(ndarray::IxDyn(value.shape()), values)
        .map_err(|error| NdArrayValueError::Message(format!("array conversion failed: {error}")))
}

fn arrayd_to_host(value: &ArrayD<f64>, dtype: DType) -> Result<NdArrayValue, NdArrayValueError> {
    let shape: Vec<usize> = value.shape().to_vec();
    let values: Vec<ndarray_host::Num> = value.iter().map(|item| num_f(*item)).collect();
    NdArrayValue::from_storage(shape, numeric_storage(&values, dtype))
}

fn num_f(value: f64) -> ndarray_host::Num {
    ndarray_host::Num::F(value)
}
// ---------------------------------------------------------------------------
// Convolution, window reductions and top-k
// ---------------------------------------------------------------------------

/// Source `_conv_general_permutations` for `NCHW`-style specs.
/// The `(lhs_perm, rhs_perm, out_perm)` axis permutations.
pub type ConvPermutations = (Vec<usize>, Vec<usize>, Vec<usize>);

pub fn conv_general_permutations(
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
) -> Result<ConvPermutations, NdArrayValueError> {
    let index_of = |spec: &str, needle: char| -> Result<usize, NdArrayValueError> {
        spec.chars()
            .position(|value| value == needle)
            .ok_or_else(|| {
                NdArrayValueError::Message(format!(
                    "conv dimension numbers: {spec} is missing {needle}"
                ))
            })
    };
    let rhs_o = index_of(rhs_spec, 'O')?;
    let rhs_i = index_of(rhs_spec, 'I')?;
    let mut rhs_perm = vec![rhs_o, rhs_i];
    rhs_perm.extend(
        rhs_spec
            .chars()
            .enumerate()
            .filter(|(_, value)| *value != 'O' && *value != 'I')
            .map(|(index, _)| index),
    );
    let spatial_order = |name: &str| -> Result<Vec<usize>, NdArrayValueError> {
        let mut spatial: Vec<usize> = name
            .chars()
            .enumerate()
            .filter(|(_, value)| *value != 'N' && *value != 'C')
            .map(|(index, _)| index)
            .collect();
        let mut keyed: Vec<(usize, usize)> = Vec::with_capacity(spatial.len());
        for index in spatial.drain(..) {
            let label = name
                .chars()
                .nth(index)
                .ok_or_else(|| NdArrayValueError::Message("invalid conv spec".to_owned()))?;
            keyed.push((rhs_spec.find(label).unwrap_or(usize::MAX), index));
        }
        keyed.sort_by_key(|(key, _)| *key);
        Ok(keyed.into_iter().map(|(_, index)| index).collect())
    };
    let mut lhs_perm = vec![index_of(lhs_spec, 'N')?, index_of(lhs_spec, 'C')?];
    lhs_perm.extend(spatial_order(lhs_spec)?);
    let mut out_perm = vec![index_of(out_spec, 'N')?, index_of(out_spec, 'C')?];
    out_perm.extend(spatial_order(out_spec)?);
    Ok((lhs_perm, rhs_perm, out_perm))
}

/// Source `padtype_to_pads`.
pub fn padtype_to_pads(
    in_shape: &[usize],
    filter_shape: &[usize],
    window_strides: &[usize],
    padding: &str,
) -> Result<Vec<(usize, usize)>, NdArrayValueError> {
    let upper = padding.to_ascii_uppercase();
    if upper == "SAME" || upper == "SAME_LOWER" {
        let mut out = Vec::with_capacity(in_shape.len());
        for dim in 0..in_shape.len() {
            let stride = window_strides[dim];
            let in_size = in_shape[dim];
            let filter = filter_shape[dim];
            let out_size = in_size.div_ceil(stride);
            let pad_size = (out_size.saturating_sub(1) * stride + filter).saturating_sub(in_size);
            out.push((pad_size / 2, pad_size - pad_size / 2));
        }
        if upper == "SAME" {
            return Ok(out);
        }
        return Ok(out.into_iter().map(|(low, high)| (high, low)).collect());
    }
    Ok(vec![(0, 0); in_shape.len()])
}

/// Source `_dilate` (two leading non-spatial dimensions).
pub fn dilate(
    operand: &NdArrayValue,
    factors: &[usize],
    fill_value: f64,
) -> Result<NdArrayValue, NdArrayValueError> {
    if operand.ndim() < 2 || factors.len() != operand.ndim() - 2 {
        return Err(NdArrayValueError::Message(
            "dilate: factors must match the spatial rank".to_owned(),
        ));
    }
    let mut config = vec![(0i64, 0i64, 0i64); operand.ndim()];
    for (dim, factor) in factors.iter().enumerate() {
        config[dim + 2] = (0, 0, *factor as i64 - 1);
    }
    pad(operand, NdArrayScalar::F64(fill_value), &config)
}

/// Materialized convolution view.
pub struct ConvView {
    pub view: NdArrayValue,
    pub out_shape: Vec<usize>,
    pub filter_shape: Vec<usize>,
}

/// Source `_conv_view` (materialized instead of `as_strided`).
pub fn conv_view(
    lhs: &NdArrayValue,
    rhs_shape: &[usize],
    window_strides: &[usize],
    pads: &[(usize, usize)],
    pad_value: f64,
) -> Result<ConvView, NdArrayValueError> {
    if lhs.ndim() < 2 || lhs.ndim() != rhs_shape.len() || lhs.shape()[1] != rhs_shape[1] {
        return Err(NdArrayValueError::Message("Dimension mismatch".to_owned()));
    }
    if window_strides.len() != rhs_shape.len() - 2 {
        return Err(NdArrayValueError::Message(
            "Wrong number of strides for spatial dimensions".to_owned(),
        ));
    }
    if pads.len() != rhs_shape.len() - 2 {
        return Err(NdArrayValueError::Message(
            "Wrong number of pads for spatial dimensions".to_owned(),
        ));
    }
    let mut config = vec![(0i64, 0i64, 0i64); lhs.ndim()];
    for (dim, (low, high)) in pads.iter().enumerate() {
        config[dim + 2] = (*low as i64, *high as i64, 0);
    }
    let padded = pad(lhs, NdArrayScalar::F64(pad_value), &config)?;
    let spatial_rank = rhs_shape.len() - 2;
    let mut out_shape = Vec::with_capacity(spatial_rank);
    for dim in 0..spatial_rank {
        let in_size = padded.shape()[dim + 2];
        let filter = rhs_shape[dim + 2];
        out_shape.push((in_size - filter) / window_strides[dim] + 1);
    }
    let batch = lhs.shape()[0];
    let channels = lhs.shape()[1];
    let mut view_shape = vec![batch];
    view_shape.extend(out_shape.iter().copied());
    view_shape.push(channels);
    view_shape.extend(rhs_shape[2..].iter().copied());
    let view_size: usize = view_shape.iter().product();
    let padded_values = storage_nums(padded.storage());
    let padded_strides = ndarray_host::row_major_strides(padded.shape());
    let mut values = Vec::with_capacity(view_size);
    // Iterate [batch, out_spatial..., channel, filter_spatial...].
    let out_count: usize = out_shape.iter().product();
    let filter_count: usize = rhs_shape[2..].iter().product();
    let mut out_index = vec![0usize; spatial_rank];
    let mut filter_index = vec![0usize; spatial_rank];
    for n in 0..batch {
        for out_flat in 0..out_count {
            let mut remainder = out_flat;
            for dim in (0..spatial_rank).rev() {
                out_index[dim] = remainder % out_shape[dim];
                remainder /= out_shape[dim];
            }
            for c in 0..channels {
                for filter_flat in 0..filter_count {
                    let mut remainder = filter_flat;
                    for dim in (0..spatial_rank).rev() {
                        filter_index[dim] = remainder % rhs_shape[dim + 2];
                        remainder /= rhs_shape[dim + 2];
                    }
                    let mut offset = n * padded_strides[0] + c * padded_strides[1];
                    for dim in 0..spatial_rank {
                        offset += (out_index[dim] * window_strides[dim] + filter_index[dim])
                            * padded_strides[dim + 2];
                    }
                    values.push(padded_values[offset]);
                }
            }
        }
    }
    let view = NdArrayValue::from_storage(
        view_shape,
        ndarray_host::nums_to_storage(&values, padded.dtype()),
    )?;
    Ok(ConvView {
        view,
        out_shape,
        filter_shape: rhs_shape[2..].to_vec(),
    })
}

/// Source `_conv` as an explicit contraction over the materialized view.
pub fn conv_from_view(
    view: &ConvView,
    rhs: &NdArrayValue,
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    let batch = view.view.shape()[0];
    let out_count: usize = view.out_shape.iter().product();
    let channels = rhs.shape()[1];
    let out_channels = rhs.shape()[0];
    let filter_count: usize = view.filter_shape.iter().product();
    let view_values = storage_nums(view.view.storage());
    let rhs_values = storage_nums(rhs.storage());
    let rhs_f64: Vec<f64> = rhs_values
        .iter()
        .map(|value| ndarray_host::num_to_f64(*value))
        .collect();
    let out_size = batch * out_channels * out_count;
    let mut out = vec![0.0f64; out_size];
    for n in 0..batch {
        for spatial in 0..out_count {
            for o in 0..out_channels {
                let mut accumulator = 0.0f64;
                for c in 0..channels {
                    for k in 0..filter_count {
                        let view_offset =
                            ((n * out_count + spatial) * channels + c) * filter_count + k;
                        let rhs_offset = (o * channels + c) * filter_count + k;
                        accumulator += ndarray_host::num_to_f64(view_values[view_offset])
                            * rhs_f64[rhs_offset];
                    }
                }
                out[(n * out_channels + o) * out_count + spatial] = accumulator;
            }
        }
    }
    let mut shape = vec![batch, out_channels];
    shape.extend(view.out_shape.iter().copied());
    let values: Vec<Num> = out.into_iter().map(Num::F).collect();
    NdArrayValue::from_storage(shape, ndarray_host::nums_to_storage(&values, dtype))
}

/// Source `_conv`.
pub fn conv(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    window_strides: &[usize],
    pads: &[(usize, usize)],
) -> Result<NdArrayValue, NdArrayValueError> {
    let view = conv_view(lhs, rhs.shape(), window_strides, pads, 0.0)?;
    let dtype = ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
    conv_from_view(&view, rhs, dtype)
}

/// Source `conv_with_general_padding`.
pub fn conv_with_general_padding(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    window_strides: &[usize],
    pads: &[(usize, usize)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let lhs = if lhs_dilation.iter().any(|factor| *factor > 1) {
        dilate(lhs, lhs_dilation, 0.0)?
    } else {
        lhs.clone()
    };
    let rhs = if rhs_dilation.iter().any(|factor| *factor > 1) {
        dilate(rhs, rhs_dilation, 0.0)?
    } else {
        rhs.clone()
    };
    conv(&lhs, &rhs, window_strides, pads)
}

/// Source `conv_general_dilated`.
pub fn conv_general_dilated(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    window_strides: &[usize],
    padding: &str,
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
    dimension_numbers: &(String, String, String),
) -> Result<NdArrayValue, NdArrayValueError> {
    let (lhs_spec, rhs_spec, out_spec) = dimension_numbers;
    let (lhs_perm, rhs_perm, out_perm) = conv_general_permutations(lhs_spec, rhs_spec, out_spec)?;
    let trans_lhs = transpose(lhs, Some(&lhs_perm))?;
    let trans_rhs = transpose(rhs, Some(&rhs_perm))?;
    let pads = padtype_to_pads(
        &trans_lhs.shape()[2..],
        &trans_rhs.shape()[2..],
        window_strides,
        padding,
    )?;
    let out = conv_with_general_padding(
        &trans_lhs,
        &trans_rhs,
        window_strides,
        &pads,
        lhs_dilation,
        rhs_dilation,
    )?;
    // `np.argsort(out_perm)` restores the source output layout.
    let mut inverse = vec![0usize; out_perm.len()];
    for (position, dim) in out_perm.iter().enumerate() {
        inverse[*dim] = position;
    }
    transpose(&out, Some(&inverse))
}

/// Source `reduce_window`.
pub fn reduce_window(
    operand: &NdArrayValue,
    init_value: NdArrayScalar,
    computation: ReduceComputation,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &str,
    base_dilation: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let pads = padtype_to_pads(operand.shape(), window_dimensions, window_strides, padding)?;
    let mut wrapped_shape: Vec<isize> = vec![1, 1];
    wrapped_shape.extend(operand.shape().iter().map(|size| *size as isize));
    let mut wrapped = operand.reshape(&wrapped_shape)?;
    let init_f64 = host_scalar_to_f64(init_value);
    if base_dilation.iter().any(|factor| *factor > 1) {
        wrapped = dilate(&wrapped, base_dilation, init_f64)?;
    }
    let mut rhs_shape = wrapped.shape()[..2].to_vec();
    rhs_shape.extend(window_dimensions.iter().copied());
    let view = conv_view(&wrapped, &rhs_shape, window_strides, &pads, init_f64)?;
    let window_rank = window_dimensions.len();
    // The last axes of the view are the channel axis plus the window axes.
    let axes: Vec<isize> = ((view.view.ndim() - window_rank - 1)..view.view.ndim())
        .map(|axis| axis as isize)
        .collect();
    let reduced = reduce(&view.view, init_value, computation, &axes)?;
    // Drop the leading batch placeholder dimension.
    let mut out_shape: Vec<isize> = reduced.shape()[1..]
        .iter()
        .map(|size| *size as isize)
        .collect();
    if out_shape.is_empty() {
        out_shape.push(1);
    }
    let reshaped = reduced.reshape(&out_shape)?;
    Ok(reshaped)
}

fn host_scalar_to_f64(value: NdArrayScalar) -> f64 {
    match value {
        NdArrayScalar::Bool(flag) => {
            if flag {
                1.0
            } else {
                0.0
            }
        }
        NdArrayScalar::I64(value) => value as f64,
        NdArrayScalar::U64(value) => value as f64,
        NdArrayScalar::F32(value) => f64::from(value),
        NdArrayScalar::F64(value) => value,
        NdArrayScalar::C64(value) => f64::from(value.re),
        NdArrayScalar::C128(value) => value.re,
    }
}

/// Source `top_k`.
pub fn top_k(
    operand: &NdArrayValue,
    k: usize,
    axis: isize,
    is_stable: bool,
) -> Result<(NdArrayValue, NdArrayValue), NdArrayValueError> {
    let rank = operand.ndim() as isize;
    let axis = if axis < 0 { rank + axis } else { axis };
    if axis < 0 || axis >= rank {
        return Err(NdArrayValueError::AxisOutOfBounds {
            axis: axis as usize,
            ndim: operand.ndim(),
        });
    }
    let axis = axis as usize;
    let flipped = rev(operand, &[axis])?;
    let mut indices = argsort(&flipped, axis as isize)?;
    indices = do_flip_indices(&indices, operand.shape()[axis], axis)?;
    let mut ranges: Vec<(usize, usize)> =
        operand.shape().iter().map(|size| (0usize, *size)).collect();
    ranges[axis] = (0, k.min(operand.shape()[axis]));
    let sliced = indices.slice_ranges(&ranges)?;
    let values = gather_along_axis(operand, &sliced, axis as isize)?;
    let _ = is_stable;
    Ok((values, sliced.cast(DType::Int32)?))
}

fn do_flip_indices(
    indices: &NdArrayValue,
    axis_size: usize,
    axis: usize,
) -> Result<NdArrayValue, NdArrayValueError> {
    let flipped = rev(indices, &[axis])?;
    let size = axis_size as i64 - 1;
    let flipped_values = match flipped.storage() {
        NdArrayStorage::I64(values) => values.clone(),
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "top_k",
                dtype: other.dtype(),
            });
        }
    };
    let values: Vec<Num> = flipped_values
        .into_iter()
        .map(|value| Num::I(i128::from(size - value)))
        .collect();
    NdArrayValue::from_storage(
        indices.shape().to_vec(),
        ndarray_host::nums_to_storage(&values, DType::Int64),
    )
}

// ---------------------------------------------------------------------------
// Special functions (`scipy.special` -> `so-special`)
// ---------------------------------------------------------------------------

fn special_unary(
    x: &NdArrayValue,
    operation: impl Fn(f64) -> f64,
) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let result = as_f64(x)?.map_float(operation)?;
    cast_like(&result, dtype)
}

fn special_binary(
    dtype: DType,
    left: &NdArrayValue,
    right: &NdArrayValue,
    operation: impl Fn(f64, f64) -> f64,
) -> Result<NdArrayValue, NdArrayValueError> {
    let shape = broadcast_shapes(left.shape(), right.shape())?;
    let left = left.broadcast_to(&shape)?.cast(DType::Float64)?;
    let right = right.broadcast_to(&shape)?.cast(DType::Float64)?;
    let left_values = f64_values(&left)?;
    let right_values = f64_values(&right)?;
    let values: Vec<f64> = left_values
        .iter()
        .zip(right_values.iter())
        .map(|(left, right)| operation(*left, *right))
        .collect();
    cast_like(
        &NdArrayValue::from_storage(shape, NdArrayStorage::F64(values))?,
        dtype,
    )
}

fn scalar_betainc(a: f64, b: f64, x: f64) -> f64 {
    let a_is_zero = a == 0.0 || b == f64::INFINITY;
    let b_is_zero = b == 0.0 || a == f64::INFINITY;
    let x_is_zero = x == 0.0;
    let x_is_one = x == 1.0;

    if a.is_nan()
        || b.is_nan()
        || x.is_nan()
        || a < 0.0
        || b < 0.0
        || x < 0.0
        || x > 1.0
        || (a_is_zero && b_is_zero)
    {
        return f64::NAN;
    }
    if (a_is_zero && !x_is_zero) || (b_is_zero && x_is_one) {
        return 1.0;
    }
    if (b_is_zero && !x_is_one) || (a_is_zero && x_is_zero) {
        return 0.0;
    }
    if x_is_zero {
        return 0.0;
    }
    if x_is_one {
        return 1.0;
    }
    so_special::betainc(a, b, x)
}

fn scalar_igamma(a: f64, x: f64) -> f64 {
    let a_is_zero = a == 0.0;
    let x_is_zero = x == 0.0;
    let a_is_inf = a == f64::INFINITY;
    let x_is_inf = x == f64::INFINITY;

    if a.is_nan()
        || x.is_nan()
        || a < 0.0
        || x < 0.0
        || (a_is_zero && x_is_zero)
        || (a_is_inf && x_is_inf)
    {
        return f64::NAN;
    }
    if x_is_inf {
        return 1.0;
    }
    if x_is_zero || a_is_inf {
        return 0.0;
    }
    if a_is_zero {
        return if x >= 1.0 { 1.0 } else { f64::NAN };
    }
    so_special::gammainc(a, x)
}

fn scalar_igammac(a: f64, x: f64) -> f64 {
    let a_is_zero = a == 0.0;
    let x_is_zero = x == 0.0;
    let a_is_inf = a == f64::INFINITY;
    let x_is_inf = x == f64::INFINITY;

    if a.is_nan()
        || x.is_nan()
        || a < 0.0
        || x < 0.0
        || (a_is_zero && x_is_zero)
        || (a_is_inf && x_is_inf)
    {
        return f64::NAN;
    }
    if x_is_inf || a_is_zero {
        return 0.0;
    }
    if a_is_inf || x_is_zero {
        return 1.0;
    }
    so_special::gammaincc(a, x)
}

/// Source `betainc`.
pub fn betainc(a: &NdArrayValue, b: &NdArrayValue, x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let shape = broadcast_shapes(&broadcast_shapes(a.shape(), b.shape())?, x.shape())?;
    let a = a.broadcast_to(&shape)?.cast(DType::Float64)?;
    let b = b.broadcast_to(&shape)?.cast(DType::Float64)?;
    let x = x.broadcast_to(&shape)?.cast(DType::Float64)?;
    let a_values = f64_values(&a)?;
    let b_values = f64_values(&b)?;
    let x_values = f64_values(&x)?;
    let values: Vec<f64> = a_values
        .iter()
        .zip(b_values.iter())
        .zip(x_values.iter())
        .map(|((a, b), x)| scalar_betainc(*a, *b, *x))
        .collect();
    cast_like(
        &NdArrayValue::from_storage(shape, NdArrayStorage::F64(values))?,
        dtype,
    )
}

/// Source `lgamma`.
pub fn lgamma(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::lgamma)
}

/// Source `digamma`.
pub fn digamma(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::digamma)
}

/// Source `igamma` (`scipy.special.gammainc`).
pub fn igamma(a: &NdArrayValue, x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_binary(x.dtype(), a, x, scalar_igamma)
}

/// Source `igammac` (`scipy.special.gammaincc`).
pub fn igammac(a: &NdArrayValue, x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_binary(x.dtype(), a, x, scalar_igammac)
}

/// Source `erf`.
pub fn erf(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::erf)
}

/// Source `erfc`.
pub fn erfc(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::erfc)
}

/// Source `erf_inv`.
pub fn erf_inv(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::erfinv)
}

/// Source `bessel_i0e`.
pub fn bessel_i0e(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::bessel_i0e)
}

/// Source `bessel_i1e`.
pub fn bessel_i1e(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::bessel_i1e)
}

/// Source `ragged_dot`: grouped matrix products selected by row ranges.
pub fn ragged_dot(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    group_sizes: &NdArrayValue,
) -> Result<NdArrayValue, NdArrayValueError> {
    if lhs.ndim() != 2 || rhs.ndim() != 3 || group_sizes.ndim() != 1 {
        return Err(NdArrayValueError::Message(
            "ragged_dot expects lhs [m, k], rhs [groups, k, n] and group_sizes [groups]".to_owned(),
        ));
    }
    let (m, lhs_k) = (lhs.shape()[0], lhs.shape()[1]);
    let (groups, rhs_k, n) = (rhs.shape()[0], rhs.shape()[1], rhs.shape()[2]);
    if lhs_k != rhs_k || groups != group_sizes.shape()[0] {
        return Err(NdArrayValueError::Message(
            "ragged_dot dimension mismatch".to_owned(),
        ));
    }
    if lhs.dtype() != rhs.dtype() {
        return Err(NdArrayValueError::Message(
            "ragged_dot requires matching operand dtypes".to_owned(),
        ));
    }
    let sizes = match group_sizes.storage() {
        NdArrayStorage::I32(values) => values.iter().map(|value| i64::from(*value)).collect(),
        NdArrayStorage::I64(values) => values.clone(),
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "ragged_dot:group_sizes",
                dtype: other.dtype(),
            });
        }
    };
    let zero = NdArrayValue::zeros(vec![m, n], lhs.dtype())?;
    let mut out = zero.clone();
    let mut start = 0_i64;
    for (group, size) in sizes.iter().enumerate() {
        let stop = start + *size;
        if stop > m as i64 {
            return Err(NdArrayValueError::Message(
                "ragged_dot group sizes exceed the row count".to_owned(),
            ));
        }
        let rows: Vec<i64> = (0..m as i64)
            .filter(|row| *row >= start && *row < stop)
            .collect();
        if rows.is_empty() {
            start = stop;
            continue;
        }
        let slice = rhs.slice_ranges(&[(group, group + 1), (0, rhs_k), (0, n)])?;
        let matrix = slice.reshape(&[rhs_k as isize, n as isize])?;
        let product = dot_general(lhs, &matrix, &((vec![1], vec![0]), (vec![], vec![])))?;
        let mut mask_values = Vec::with_capacity(m * n);
        for row in 0..m {
            let selected = (row as i64) >= start && (row as i64) < stop;
            for _ in 0..n {
                mask_values.push(selected);
            }
        }
        let mask = NdArrayValue::from_storage(vec![m, n], NdArrayStorage::Bool(mask_values))?;
        out = out.binary(&where_select(&mask, &product, &zero)?, BinOp::Add)?;
        start = stop;
    }
    Ok(out)
}

/// Source `ndtr` (standard normal CDF).
pub fn ndtr(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::norm_cdf)
}

/// Source `log_ndtr`.
pub fn log_ndtr(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::log_ndtr)
}

/// Source `ndtri` (inverse standard normal CDF).
pub fn ndtri(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::norm_ppf)
}

fn wrap_imag_f32(im: f32) -> f32 {
    if !im.is_finite() {
        return im;
    }
    let pi = std::f32::consts::PI;
    let tau = std::f32::consts::TAU;
    let mut m = (im + pi) % tau;
    if m < 0.0 {
        m += tau;
    }
    m - pi
}

fn wrap_imag_f64(im: f64) -> f64 {
    if !im.is_finite() {
        return im;
    }
    let pi = std::f64::consts::PI;
    let tau = std::f64::consts::TAU;
    let mut m = (im + pi) % tau;
    if m < 0.0 {
        m += tau;
    }
    m - pi
}

fn complex_logaddexp_f32(a: Complex32, b: Complex32) -> Complex32 {
    if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
        return Complex32::new(f32::NAN, f32::NAN);
    }
    let c = if (a.re, a.im) >= (b.re, b.im) { a } else { b };
    let delta = (a + b) - c * Complex32::new(2.0, 0.0);
    let res = c + (Complex32::new(1.0, 0.0) + delta.exp()).ln();
    Complex32::new(res.re, wrap_imag_f32(res.im))
}

fn complex_logaddexp_f64(a: Complex64, b: Complex64) -> Complex64 {
    if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    let c = if (a.re, a.im) >= (b.re, b.im) { a } else { b };
    let delta = (a + b) - c * Complex64::new(2.0, 0.0);
    let res = c + (Complex64::new(1.0, 0.0) + delta.exp()).ln();
    Complex64::new(res.re, wrap_imag_f64(res.im))
}

/// Source `logaddexp`.
pub fn logaddexp(x: &NdArrayValue, y: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = crate::_src::ndarray_host::numpy_result_type(&[x.dtype(), y.dtype()])?;
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        return zip_complex(x, y, complex_logaddexp_f32, complex_logaddexp_f64);
    }
    let shape = broadcast_shapes(x.shape(), y.shape())?;
    let x_values = f64_values(&x.broadcast_to(&shape)?.cast(DType::Float64)?)?;
    let y_values = f64_values(&y.broadcast_to(&shape)?.cast(DType::Float64)?)?;
    let values: Vec<f64> = x_values
        .iter()
        .zip(y_values.iter())
        .map(|(x, y)| so_special::logaddexp(*x, *y))
        .collect();
    cast_like(
        &NdArrayValue::from_storage(shape, NdArrayStorage::F64(values))?,
        dtype,
    )
}

/// Source `expit`.
pub fn expit(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::expit)
}

/// Source `logit`.
pub fn logit(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::logit)
}
