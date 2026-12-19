//! Port of `jax/_src/scipy/fft.py`: the type-2 DCT family over host arrays.
//!
//! The source expresses `dct` through `jnp.fft.rfft`; here the same transform
//! is evaluated with the direct cosine sum, which is exact up to floating
//! point evaluation order. `norm` follows scipy: `None`/`"backward"` use the
//! unnormalised pair and `"ortho"` the orthonormal pair.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, nums_to_storage, storage_to_nums};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn complex_parts(values: &[Num]) -> (Vec<f64>, Vec<f64>) {
    let mut real = Vec::with_capacity(values.len());
    let mut imag = Vec::with_capacity(values.len());
    for value in values {
        if let Num::C(re, im) = value {
            real.push(*re);
            imag.push(*im);
        } else {
            real.push(crate::_src::host_array::num_to_f64(*value));
            imag.push(0.0);
        }
    }
    (real, imag)
}

fn build(values: Vec<Num>, shape: &[usize], dtype: DType) -> CoreIrValue {
    Arc::new(
        HostArray::from_storage(shape.to_vec(), nums_to_storage(&values, dtype))
            .expect("fft result shape matches the buffer"),
    ) as CoreIrValue
}

fn float_dtype(input: DType) -> DType {
    match input {
        DType::Float64 | DType::Complex128 => DType::Float64,
        _ => DType::Float32,
    }
}

/// Type-2 DCT / IDCT along a single lane using SIMD $O(N \log N)$ `rustfft`.
fn dct_lane(values: &[f64], length: usize, norm: &str, transform: bool) -> Vec<f64> {
    use num_complex::Complex64;
    use rustfft::FftPlanner;

    if length == 0 {
        return Vec::new();
    }
    let mut output = vec![0.0; length];
    let n_f = length as f64;
    let half_angle = std::f64::consts::PI / (2.0 * n_f);
    let mut planner = FftPlanner::<f64>::new();

    if transform {
        // Makhoul's O(N log N) DCT-II via N-point FFT of reordered even/odd indices.
        let mut buf = vec![Complex64::new(0.0, 0.0); length];
        for i in 0..length {
            let src = if i < length.div_ceil(2) {
                2 * i
            } else {
                2 * (length - i) - 1
            };
            let v = values.get(src).copied().unwrap_or(0.0);
            buf[i] = Complex64::new(v, 0.0);
        }
        planner.plan_fft_forward(length).process(&mut buf);
        for (k, slot) in output.iter_mut().enumerate() {
            let theta = -half_angle * k as f64;
            let twiddle = Complex64::new(theta.cos(), theta.sin());
            let sum = (buf[k] * twiddle).re;
            *slot = match norm {
                "ortho" if k == 0 => sum / n_f.sqrt(),
                "ortho" => sum * (2.0 / n_f).sqrt(),
                _ => 2.0 * sum,
            };
        }
    } else {
        // Inverse DCT-II (DCT-III) via N-point inverse FFT of twiddled spectrum.
        let mut buf = vec![Complex64::new(0.0, 0.0); length];
        for k in 0..length {
            let yk = values.get(k).copied().unwrap_or(0.0);
            let scaled = match norm {
                "ortho" if k == 0 => yk / n_f.sqrt(),
                "ortho" => yk * (2.0 / n_f).sqrt(),
                _ if k == 0 => yk / (2.0 * n_f),
                _ => yk / n_f,
            };
            let theta = half_angle * k as f64;
            buf[k] = Complex64::new(theta.cos(), theta.sin()) * scaled;
        }
        // Standard Makhoul scaling puts 0.5 factor on k=0 vs k>0 when using full IFFT:
        // Wait: X_0 is real and sum_{k=1}^{N-1} is doubled by Hermitian symmetry.
        // Using forward DFT on half-spectrum: re(buf[0] + sum_{k=1}^{N-1} buf[k] * exp(...)).
        // Exact match with N-point inverse FFT (unscaled):
        planner.plan_fft_inverse(length).process(&mut buf);
        for i in 0..length {
            let dst = if i < length.div_ceil(2) {
                2 * i
            } else {
                2 * (length - i) - 1
            };
            output[dst] = buf[i].re;
        }
    }
    output
}

fn transform_axis(
    x: &CoreIrValue,
    axis: isize,
    n: Option<usize>,
    norm: &str,
    inverse: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?;
    let shape = array.shape().to_vec();
    if shape.is_empty() {
        return Err(value_error("dct requires an array with at least one axis"));
    }
    let rank = shape.len();
    let axis = if axis < 0 {
        (rank as isize + axis) as usize
    } else {
        axis as usize
    };
    if axis >= rank {
        return Err(value_error("axis is out of bounds"));
    }
    let length = n.unwrap_or(shape[axis]);
    let mut resized = shape.clone();
    resized[axis] = length;
    let strides_in = crate::_src::host_array::row_major_strides(&shape);
    let strides_out = crate::_src::host_array::row_major_strides(&resized);
    let lanes: usize = shape.iter().product::<usize>() / shape[axis].max(1);
    let (real_values, imag_values) = complex_parts(&storage_to_nums(array.storage()));
    let mut real_out = vec![0.0; resized.iter().product::<usize>()];
    let mut imag_out = vec![0.0; real_out.len()];
    let kept_dims: Vec<usize> = (0..rank).filter(|&dim| dim != axis).collect();
    let kept_shape: Vec<usize> = kept_dims.iter().map(|&dim| shape[dim]).collect();
    let kept_strides = crate::_src::host_array::row_major_strides(&kept_shape);
    for lane in 0..lanes {
        let mut lane_real = vec![0.0; length];
        let mut lane_imag = vec![0.0; length];
        let mut base = 0usize;
        let mut remainder = lane;
        for (position, &dim) in kept_dims.iter().enumerate() {
            let coordinate = remainder.checked_div(kept_strides[position]).unwrap_or(0);
            remainder %= kept_strides[position].max(1);
            base += coordinate * strides_in[dim];
        }
        for index in 0..shape[axis].min(length) {
            lane_real[index] = real_values[base + index * strides_in[axis]];
            lane_imag[index] = imag_values[base + index * strides_in[axis]];
        }
        let transformed_real = dct_lane(&lane_real, length, norm, !inverse);
        let transformed_imag = dct_lane(&lane_imag, length, norm, !inverse);
        let mut base = 0usize;
        let mut remainder = lane;
        for (position, &dim) in kept_dims.iter().enumerate() {
            let coordinate = remainder.checked_div(kept_strides[position]).unwrap_or(0);
            remainder %= kept_strides[position].max(1);
            base += coordinate * strides_out[dim];
        }
        for index in 0..length {
            real_out[base + index * strides_out[axis]] = transformed_real[index];
            imag_out[base + index * strides_out[axis]] = transformed_imag[index];
        }
    }
    let complex_input = matches!(array.dtype(), DType::Complex64 | DType::Complex128);
    let dtype = if complex_input {
        if float_dtype(array.dtype()) == DType::Float64 {
            DType::Complex128
        } else {
            DType::Complex64
        }
    } else {
        float_dtype(array.dtype())
    };
    let values: Vec<Num> = if complex_input {
        real_out
            .into_iter()
            .zip(imag_out)
            .map(|(re, im)| Num::C(re, im))
            .collect()
    } else {
        real_out.into_iter().map(Num::F).collect()
    };
    Ok(build(values, &resized, dtype))
}

fn check_norm(name: &str, norm: &str) -> Result<(), CoreIrError> {
    if !matches!(norm, "backward" | "ortho" | "none") {
        return Err(value_error(format!(
            "jax.scipy.fft.{name}: norm={norm:?} is not implemented"
        )));
    }
    Ok(())
}

/// `jax.scipy.fft.dct` (type 2 only, as in the source).
pub fn dct(
    x: &CoreIrValue,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("jax.scipy.fft.dct: type {type_} is not implemented"),
        )));
    }
    let norm = norm.unwrap_or("none");
    check_norm("dct", norm)?;
    transform_axis(x, axis, n, norm, false)
}

/// `jax.scipy.fft.idct` (type 2 only, as in the source).
pub fn idct(
    x: &CoreIrValue,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("jax.scipy.fft.idct: type {type_} is not implemented"),
        )));
    }
    let norm = norm.unwrap_or("none");
    check_norm("idct", norm)?;
    transform_axis(x, axis, n, norm, true)
}

/// `jax.scipy.fft.dctn`: compose 1-D DCTs over `axes` (default all axes).
pub fn dctn(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    transform_nd(x, type_, s, axes, norm, false)
}

/// `jax.scipy.fft.idctn`.
pub fn idctn(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    transform_nd(x, type_, s, axes, norm, true)
}

fn transform_nd(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
    inverse: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("jax.scipy.fft.dctn: type {type_} is not implemented"),
        )));
    }
    let array = host(x)?;
    let rank = array.shape().len();
    let axes: Vec<isize> = match axes {
        None => (0..rank as isize).collect(),
        Some(axes) => axes.to_vec(),
    };
    if let Some(sizes) = s
        && sizes.len() != axes.len()
    {
        return Err(value_error("s must have one length per transformed axis"));
    }
    let mut current = Arc::new(host(x)?.clone()) as CoreIrValue;
    for (position, &axis) in axes.iter().enumerate() {
        let length = s.map(|sizes| sizes[position]);
        current = transform_axis(&current, axis, length, norm.unwrap_or("none"), inverse)?;
    }
    Ok(current)
}

/// Type-2 DST along one lane.
fn dst_lane(values: &[f64], length: usize, norm: &str, forward: bool) -> Vec<f64> {
    let mut output = vec![0.0; length];
    let scale = std::f64::consts::PI / (2.0 * length as f64);
    if forward {
        // Forward DST-II: y_k = 2 * sum_n x_n sin(pi (k+1) (2n+1) / (2N))
        for (k, slot) in output.iter_mut().enumerate().take(length) {
            let mut sum = 0.0;
            for (n, &value) in values.iter().enumerate().take(length) {
                sum += value * (scale * (k + 1) as f64 * (2 * n + 1) as f64).sin();
            }
            *slot = match norm {
                "ortho" if k + 1 == length => sum / (length as f64).sqrt(),
                "ortho" => sum * (2.0 / length as f64).sqrt(),
                _ => 2.0 * sum,
            };
        }
    } else {
        // Inverse DST-II (DST-III).
        for (n, slot) in output.iter_mut().enumerate().take(length) {
            *slot = match norm {
                "ortho" => {
                    let mut sum = 0.0;
                    for (k, &value) in values.iter().enumerate().take(length) {
                        let factor = if k + 1 == length {
                            1.0 / (length as f64).sqrt()
                        } else {
                            (2.0 / length as f64).sqrt()
                        };
                        sum += value * factor * (scale * (k + 1) as f64 * (2 * n + 1) as f64).sin();
                    }
                    sum
                }
                _ => {
                    let mut sum = values[length - 1]
                        * (scale * length as f64 * (2 * n + 1) as f64).sin();
                    for (k, &value) in values.iter().enumerate().take(length - 1) {
                        sum += 2.0 * value * (scale * (k + 1) as f64 * (2 * n + 1) as f64).sin();
                    }
                    sum / (2.0 * length as f64)
                }
            };
        }
    }
    output
}

fn transform_dst_axis(
    x: &CoreIrValue,
    axis: isize,
    n: Option<usize>,
    norm: &str,
    inverse: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?;
    let shape = array.shape().to_vec();
    if shape.is_empty() {
        return Err(value_error("dst requires an array with at least one axis"));
    }
    let rank = shape.len();
    let axis = if axis < 0 {
        (rank as isize + axis) as usize
    } else {
        axis as usize
    };
    if axis >= rank {
        return Err(value_error("axis is out of bounds"));
    }
    let length = n.unwrap_or(shape[axis]);
    let mut resized = shape.clone();
    resized[axis] = length;
    let strides_in = crate::_src::host_array::row_major_strides(&shape);
    let strides_out = crate::_src::host_array::row_major_strides(&resized);
    let lanes: usize = shape.iter().product::<usize>() / shape[axis].max(1);
    let (real_values, imag_values) = complex_parts(&storage_to_nums(array.storage()));
    let mut real_out = vec![0.0; resized.iter().product::<usize>()];
    let mut imag_out = vec![0.0; real_out.len()];
    let kept_dims: Vec<usize> = (0..rank).filter(|&dim| dim != axis).collect();
    let kept_shape: Vec<usize> = kept_dims.iter().map(|&dim| shape[dim]).collect();
    let kept_strides = crate::_src::host_array::row_major_strides(&kept_shape);
    for lane in 0..lanes {
        let mut lane_real = vec![0.0; length];
        let mut lane_imag = vec![0.0; length];
        let mut base = 0usize;
        let mut remainder = lane;
        for (position, &dim) in kept_dims.iter().enumerate() {
            let coordinate = remainder.checked_div(kept_strides[position]).unwrap_or(0);
            remainder %= kept_strides[position].max(1);
            base += coordinate * strides_in[dim];
        }
        for index in 0..shape[axis].min(length) {
            lane_real[index] = real_values[base + index * strides_in[axis]];
            lane_imag[index] = imag_values[base + index * strides_in[axis]];
        }
        let transformed_real = dst_lane(&lane_real, length, norm, !inverse);
        let transformed_imag = dst_lane(&lane_imag, length, norm, !inverse);
        let mut base = 0usize;
        let mut remainder = lane;
        for (position, &dim) in kept_dims.iter().enumerate() {
            let coordinate = remainder.checked_div(kept_strides[position]).unwrap_or(0);
            remainder %= kept_strides[position].max(1);
            base += coordinate * strides_out[dim];
        }
        for index in 0..length {
            real_out[base + index * strides_out[axis]] = transformed_real[index];
            imag_out[base + index * strides_out[axis]] = transformed_imag[index];
        }
    }
    let complex_input = matches!(array.dtype(), DType::Complex64 | DType::Complex128);
    let dtype = if complex_input {
        if float_dtype(array.dtype()) == DType::Float64 {
            DType::Complex128
        } else {
            DType::Complex64
        }
    } else {
        float_dtype(array.dtype())
    };
    let values: Vec<Num> = if complex_input {
        real_out
            .into_iter()
            .zip(imag_out)
            .map(|(re, im)| Num::C(re, im))
            .collect()
    } else {
        real_out.into_iter().map(Num::F).collect()
    };
    Ok(build(values, &resized, dtype))
}

/// `jax.scipy.fft.dst` (type 2 only).
pub fn dst(
    x: &CoreIrValue,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("jax.scipy.fft.dst: type {type_} is not implemented"),
        )));
    }
    let norm = norm.unwrap_or("none");
    check_norm("dst", norm)?;
    transform_dst_axis(x, axis, n, norm, false)
}

/// `jax.scipy.fft.idst` (type 2 only).
pub fn idst(
    x: &CoreIrValue,
    type_: i32,
    n: Option<usize>,
    axis: isize,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("jax.scipy.fft.idst: type {type_} is not implemented"),
        )));
    }
    let norm = norm.unwrap_or("none");
    check_norm("idst", norm)?;
    transform_dst_axis(x, axis, n, norm, true)
}

/// `jax.scipy.fft.dstn`: compose 1-D type-2 DSTs over `axes` (default all axes).
pub fn dstn(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    transform_dst_nd(x, type_, s, axes, norm, false)
}

/// `jax.scipy.fft.idstn`.
pub fn idstn(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    transform_dst_nd(x, type_, s, axes, norm, true)
}

fn transform_dst_nd(
    x: &CoreIrValue,
    type_: i32,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Option<&str>,
    inverse: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if type_ != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("jax.scipy.fft.dstn: type {type_} is not implemented"),
        )));
    }
    let array = host(x)?;
    let rank = array.shape().len();
    let axes: Vec<isize> = match axes {
        None => (0..rank as isize).collect(),
        Some(axes) => axes.to_vec(),
    };
    if let Some(sizes) = s
        && sizes.len() != axes.len()
    {
        return Err(value_error("s must have one length per transformed axis"));
    }
    let mut current = Arc::new(host(x)?.clone()) as CoreIrValue;
    for (position, &axis) in axes.iter().enumerate() {
        let length = s.map(|sizes| sizes[position]);
        current = transform_dst_axis(&current, axis, length, norm.unwrap_or("none"), inverse)?;
    }
    Ok(current)
}
