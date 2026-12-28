//! Port of `jax/_src/scipy/fft.py`: the type-2 DCT family.
//!
//! `dct`/`idct` compose the same primitives as the source — interleave/slice/rev, `lax.fft`
//! (rfft/irfft), the `W4 = exp(-i*pi*k/N)` twiddle and the deinterleave — so the transform
//! traces, compiles through StableHLO, and rounds like the Python path. Type 2 is the only
//! type JAX implements, matching the source's `NotImplementedError`.

use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::NdArrayValue;
use crate::_src::lax::eval::host_shape;
use crate::_src::lax::fft::{fft as fft_prim, FftType};
use crate::_src::lax::lax::{
    complex, concatenate, cos_p, div_p, eq_p, iota, mul_p, neg_p, select, sin_p, slice, sqrt_p,
    sub_p, transpose,
};
use crate::_src::numpy::lax_numpy::{
    astype, binary, broadcast_to, canonicalize_axis, expand_dims, reshape, unary, value_dtype,
};
use crate::_src::numpy::ufuncs::{imag, real};
use crate::numpy::NumpyOperand;

fn not_implemented_type() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "Only DCT type 2 is implemented.",
    ))
}

fn normalize_norm(name: &str, norm: Option<&str>) -> Result<&'static str, CoreIrError> {
    match norm {
        None | Some("backward") => Ok("backward"),
        Some("ortho") => Ok("ortho"),
        Some(other) => Err(value_error(format!(
            "jax.scipy.fft.{name}: norm='{other}' is not implemented"
        ))),
    }
}

fn real_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Float64 | DType::Complex128 => DType::Float64,
        _ => DType::Float32,
    }
}

/// A constant array of `value` with `shape` (Python array literals such as `2`).
fn constant(dtype: DType, value: f64, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let scalar: CoreIrValue = match real_dtype(dtype) {
        DType::Float64 => Arc::new(NdArrayValue::from_vec_f64(vec![value])) as CoreIrValue,
        _ => Arc::new(NdArrayValue::from_vec_f32(vec![value as f32])) as CoreIrValue,
    };
    broadcast_to(&astype(&scalar, real_dtype(dtype))?, shape)
}

/// A zero array of `shape` in `dtype`; `v - v` folds on any backend.
fn zeros(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let values = iota(real_dtype(dtype), shape, 0)?;
    binary(sub_p(), &values, &values)
}

fn unary_op(
    primitive: &'static crate::_src::core::PrimitiveRef,
    x: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    unary(primitive, x)
}

fn slice_axis(
    x: &CoreIrValue,
    axis: usize,
    start: usize,
    limit: usize,
    stride: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let mut starts = vec![0usize; shape.len()];
    let mut limits = shape.clone();
    let mut strides = vec![1usize; shape.len()];
    starts[axis] = start;
    limits[axis] = limit;
    strides[axis] = stride;
    slice(x, &starts, &limits, Some(&strides))
}

/// `lax.pad(x, 0, ...)` along one axis, expressed as a concatenation with zeros.
fn pad_axis(
    x: &CoreIrValue,
    axis: usize,
    low: usize,
    high: usize,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if low == 0 && high == 0 {
        return Ok(CoreIrValue::clone(x));
    }
    let shape = host_shape(x)?;
    let mut parts: Vec<CoreIrValue> = Vec::new();
    if low > 0 {
        let mut padded = shape.clone();
        padded[axis] = low;
        parts.push(zeros(&padded, dtype)?);
    }
    parts.push(CoreIrValue::clone(x));
    if high > 0 {
        let mut padded = shape.clone();
        padded[axis] = high;
        parts.push(zeros(&padded, dtype)?);
    }
    concatenate(&parts, axis)
}

/// Resize along one axis: truncate (slice) or zero-pad to `length`, as `n`/`s` do upstream.
fn resize_axis(x: &CoreIrValue, axis: usize, length: usize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    match length.cmp(&shape[axis]) {
        std::cmp::Ordering::Equal => Ok(CoreIrValue::clone(x)),
        std::cmp::Ordering::Less => {
            let mut limits = shape.clone();
            limits[axis] = length;
            let starts = vec![0usize; shape.len()];
            slice(x, &starts, &limits, None)
        }
        std::cmp::Ordering::Greater => {
            let extra = length - shape[axis];
            let dtype = value_dtype(x)?;
            pad_axis(x, axis, 0, extra, dtype)
        }
    }
}

/// Cast to the FFT dtype (`float32`/`float64`), as `to_inexact_dtype` plus rfft's narrowing.
fn to_fft_dtype(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    astype(x, real_dtype(value_dtype(x)?))
}

/// `_dct_interleave`: `concat([x[..., ::2], rev(x[..., 1::2])], axis)`.
fn dct_interleave(x: &CoreIrValue, axis: usize) -> Result<CoreIrValue, CoreIrError> {
    let n = host_shape(x)?[axis];
    let v0 = slice_axis(x, axis, 0, n, 2)?;
    let v1 = slice_axis(x, axis, 1, n, 2)?;
    let v1 = crate::_src::lax::lax::rev(&v1, &[axis])?;
    concatenate(&[v0, v1], axis)
}

/// `_dct_deinterleave`: the inverse of [`dct_interleave`].
fn dct_deinterleave(x: &CoreIrValue, axis: usize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let n = shape[axis];
    let num_even = (n + 1) / 2;
    let v0 = slice_axis(x, axis, 0, num_even, 1)?;
    let v1 = slice_axis(x, axis, num_even, n, 1)?;
    let v1 = crate::_src::lax::lax::rev(&v1, &[axis])?;
    let v1 = if n % 2 == 1 {
        let dtype = value_dtype(x)?;
        pad_axis(&v1, axis, 0, 1, dtype)?
    } else {
        v1
    };
    let stacked = concatenate(
        &[
            expand_dims(&v0, axis as isize + 1)?,
            expand_dims(&v1, axis as isize + 1)?,
        ],
        axis + 1,
    )?;
    let mut reshaped: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
    reshaped[axis] = (2 * num_even) as isize;
    let stacked = reshape(&stacked, &reshaped)?;
    slice_axis(&stacked, axis, 0, n, 1)
}

/// Run an FFT along `axis` by moving it to the trailing position (the primitive consumes the
/// last `fft_lengths` dimensions) and moving the result back.
fn fft_along_axis(
    x: &CoreIrValue,
    axis: usize,
    fft_type: FftType,
    length: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(x)?.len();
    let mut perm: Vec<usize> = (0..rank).filter(|&dim| dim != axis).collect();
    perm.push(axis);
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in perm.iter().enumerate() {
        inverse[dim] = position;
    }
    let moved = transpose(x, &perm)?;
    let transformed = fft_prim(&moved, fft_type, &[length])?;
    transpose(&transformed, &inverse)
}

/// `_W4(N, k) = exp(-i*pi*k/N)` as `cos(theta) + i*sin(theta)`.
fn w4(k: &CoreIrValue, n: usize, sign: f64) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(k)?;
    let dtype = value_dtype(k)?;
    let theta = binary(
        mul_p(),
        &astype(k, real_dtype(dtype))?,
        // `_W4(N, k) = exp(-.5j*pi*k/N)`
        &constant(dtype, sign * std::f64::consts::PI / (2.0 * n as f64), &shape)?,
    )?;
    complex(
        &unary_op(cos_p(), &theta)?,
        &unary_op(sin_p(), &theta)?,
    )
}

/// `_dct_ortho_norm`: divide by `sqrt(factor * N)` with `factor = [4, 2, 2, ...]`.
fn dct_ortho_norm(out: &CoreIrValue, axis: usize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(out)?;
    let length = shape[axis];
    let dtype = value_dtype(out)?;
    let mut factor_shape = vec![1usize; shape.len()];
    factor_shape[axis] = length;
    let is_first = binary(
        eq_p(),
        &iota(DType::Int32, &factor_shape, axis)?,
        &zeros(&factor_shape, DType::Int32)?,
    )?;
    let factor = select(
        &is_first,
        &constant(dtype, 4.0, &factor_shape)?,
        &constant(dtype, 2.0, &factor_shape)?,
    )?;
    let scale = unary_op(
        sqrt_p(),
        &binary(
            mul_p(),
            &factor,
            &constant(dtype, length as f64, &factor_shape)?,
        )?,
    )?;
    binary(div_p(), out, &scale)
}

fn dct_like(
    x: &CoreIrValue,
    n: Option<usize>,
    axis: isize,
    norm: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    if shape.is_empty() {
        return Err(value_error("dct requires an array with at least one axis"));
    }
    let axis = canonicalize_axis(axis, shape.len())?;
    let resized = match n {
        Some(length) => resize_axis(x, axis, length)?,
        None => CoreIrValue::clone(x),
    };
    let x = to_fft_dtype(&resized)?;
    let n_len = host_shape(&x)?[axis];
    let v = dct_interleave(&x, axis)?;
    let spectrum = fft_along_axis(&v, axis, FftType::RFFT, n_len)?;
    let dtype = value_dtype(&spectrum)?;
    let bins = n_len / 2 + 1;
    let mut k_shape = vec![1usize; host_shape(&spectrum)?.len()];
    k_shape[axis] = bins;
    let k = iota(real_dtype(dtype), &k_shape, axis)?;
    let twiddled = binary(mul_p(), &spectrum, &w4(&k, n_len, -1.0)?)?;
    let tail = unary_op(neg_p(), &imag(&twiddled)?)?;
    let tail = slice_axis(&tail, axis, 1, (n_len + 1) / 2, 1)?;
    let tail = crate::_src::lax::lax::rev(&tail, &[axis])?;
    let combined = concatenate(&[real(&twiddled)?, tail], axis)?;
    let out = binary(
        mul_p(),
        &combined,
        &constant(dtype, 2.0, &host_shape(&combined)?)?,
    )?;
    if norm == "ortho" {
        dct_ortho_norm(&out, axis)
    } else {
        Ok(out)
    }
}

fn idct_like(
    x: &CoreIrValue,
    n: Option<usize>,
    axis: isize,
    norm: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    if shape.is_empty() {
        return Err(value_error("idct requires an array with at least one axis"));
    }
    let axis = canonicalize_axis(axis, shape.len())?;
    let resized = match n {
        Some(length) => resize_axis(x, axis, length)?,
        None => CoreIrValue::clone(x),
    };
    let x = to_fft_dtype(&resized)?;
    let dtype = value_dtype(&x)?;
    let n_len = host_shape(&x)?[axis];
    let x = if norm == "ortho" {
        let mut k_shape = vec![1usize; host_shape(&x)?.len()];
        k_shape[axis] = n_len;
        let is_first = binary(
            eq_p(),
            &iota(DType::Int32, &k_shape, axis)?,
            &zeros(&k_shape, DType::Int32)?,
        )?;
        let scale = select(
            &is_first,
            &constant(dtype, (4.0 * n_len as f64).sqrt(), &k_shape)?,
            &constant(dtype, (2.0 * n_len as f64).sqrt(), &k_shape)?,
        )?;
        binary(mul_p(), &x, &scale)?
    } else {
        x
    };
    let num_bins = n_len / 2 + 1;
    let re = slice_axis(&x, axis, 0, num_bins, 1)?;
    let im = slice_axis(&x, axis, (n_len + 1) / 2, n_len, 1)?;
    let im = crate::_src::lax::lax::rev(&im, &[axis])?;
    let im = pad_axis(&im, axis, 1, 0, dtype)?;
    let mut k_shape = vec![1usize; host_shape(&re)?.len()];
    k_shape[axis] = num_bins;
    let k = iota(real_dtype(dtype), &k_shape, axis)?;
    let twiddle = binary(
        mul_p(),
        &w4(&k, n_len, -1.0)?,
        &constant(dtype, 0.5, &k_shape)?,
    )?;
    let twiddle = crate::_src::numpy::ufuncs::conj(&twiddle)?;
    let spectrum = binary(
        mul_p(),
        &complex(&re, &unary_op(neg_p(), &im)?)?,
        &twiddle,
    )?;
    let v = fft_along_axis(&spectrum, axis, FftType::IRFFT, n_len)?;
    dct_deinterleave(&v, axis)
}

/// `jax.scipy.fft.dct` (type 2 only, as in the source).
pub fn dct<X: NumpyOperand + ?Sized>(
    x: &X,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> X::Output {
    X::finish(x.core_value().and_then(|v| dct_checked(&v, type_, n, axis, norm)))
}

fn dct_checked(
    x: &CoreIrValue,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(not_implemented_type());
    }
    let norm = normalize_norm("dct", norm)?;
    if matches!(value_dtype(x)?, DType::Complex64 | DType::Complex128) {
        return complex(
            &dct_like(&real(x)?, n, axis, norm)?,
            &dct_like(&imag(x)?, n, axis, norm)?,
        );
    }
    dct_like(x, n, axis, norm)
}

/// `jax.scipy.fft.idct` (type 2 only, as in the source).
pub fn idct<X: NumpyOperand + ?Sized>(
    x: &X,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> X::Output {
    X::finish(x.core_value().and_then(|v| idct_checked(&v, type_, n, axis, norm)))
}

fn idct_checked(
    x: &CoreIrValue,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(not_implemented_type());
    }
    let norm = normalize_norm("idct", norm)?;
    if matches!(value_dtype(x)?, DType::Complex64 | DType::Complex128) {
        return complex(
            &idct_like(&real(x)?, n, axis, norm)?,
            &idct_like(&imag(x)?, n, axis, norm)?,
        );
    }
    idct_like(x, n, axis, norm)
}

/// `jax.scipy.fft.dctn`: compose 1-D DCTs over `axes` (default all axes).
pub fn dctn<X: NumpyOperand + ?Sized>(
    x: &X,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> X::Output {
    X::finish(x.core_value().and_then(|v| dctn_checked(&v, type_, s, axes, norm)))
}

fn dctn_checked(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    transform_nd(x, type_, s, axes, norm, false, "dctn")
}

/// `jax.scipy.fft.idctn`.
pub fn idctn<X: NumpyOperand + ?Sized>(
    x: &X,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> X::Output {
    X::finish(x.core_value().and_then(|v| idctn_checked(&v, type_, s, axes, norm)))
}

fn idctn_checked(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    transform_nd(x, type_, s, axes, norm, true, "idctn")
}

fn transform_nd(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
    inverse: bool,
    name: &str,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(not_implemented_type());
    }
    let rank = host_shape(x)?.len();
    if let Some(sizes) = s
        && sizes.len() > rank
    {
        return Err(value_error(format!(
            "s must have at most x.ndim ({rank}) elements, got {}",
            sizes.len()
        )));
    }
    let axes: Vec<usize> = match (axes, s) {
        (Some(axes), _) => axes
            .iter()
            .map(|&axis| canonicalize_axis(axis, rank))
            .collect::<Result<_, _>>()?,
        (None, Some(sizes)) => (rank - sizes.len()..rank).collect(),
        (None, None) => (0..rank).collect(),
    };
    let norm = normalize_norm(name, norm)?;
    if matches!(value_dtype(x)?, DType::Complex64 | DType::Complex128) {
        let axes_as_isize: Vec<isize> = axes.iter().map(|&axis| axis as isize).collect();
        return complex(
            &transform_nd(
                &real(x)?,
                type_,
                s,
                Some(&axes_as_isize),
                Some(norm),
                inverse,
                name,
            )?,
            &transform_nd(
                &imag(x)?,
                type_,
                s,
                Some(&axes_as_isize),
                Some(norm),
                inverse,
                name,
            )?,
        );
    }
    // `s` resizes every transformed axis up front, exactly like the source's pad step.
    let mut current = CoreIrValue::clone(x);
    if let Some(sizes) = s {
        for (axis, &length) in axes.iter().zip(sizes.iter()) {
            current = resize_axis(&current, *axis, length)?;
        }
    }
    for &axis in &axes {
        current = if inverse {
            idct_like(&current, None, axis as isize, norm)?
        } else {
            dct_like(&current, None, axis as isize, norm)?
        };
    }
    Ok(current)
}
