//! Port of `jax/_src/scipy/signal.py` (1-D `convolve` and `correlate`).


use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::lax::eval::host_shape;
use crate::numpy::NumpyOperand;




/// Port of `jax/_src/scipy/signal.py::_convolve_nd`: promote, flip the kernel, pad by
/// mode, run `conv_general_dilated`, and squeeze the synthetic batch/channel axes.
fn convolve_nd(
    in1: &CoreIrValue,
    in2: &CoreIrValue,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    // Port of `jax/_src/scipy/signal.py::_convolve_nd`, step for step:
    // promote -> (maybe swap so in1 is the larger) -> flip the kernel -> pad by mode ->
    // conv_general_dilated -> drop the synthetic batch/channel axes.
    if !matches!(mode, "full" | "same" | "valid") {
        return Err(value_error("mode must be one of ['full', 'same', 'valid']"));
    }
    let s1 = host_shape(in1)?;
    let s2 = host_shape(in2)?;
    if s1.len() != s2.len() {
        return Err(value_error("in1 and in2 must have the same number of dimensions"));
    }
    if s1.iter().product::<usize>() == 0 || s2.iter().product::<usize>() == 0 {
        return Err(value_error(format!(
            "zero-size arrays not supported in convolutions, got shapes {} and {}.",
            python_tuple(&s1),
            python_tuple(&s2)
        )));
    }
    let (a, b) = promote_inexact_pair(in1, in2)?;
    let no_swap = s1.iter().zip(s2.iter()).all(|(x, y)| x >= y);
    let swap = s1.iter().zip(s2.iter()).all(|(x, y)| x <= y);
    if mode == "valid" && !(no_swap || swap) {
        return Err(value_error(
            "One input must be smaller than the other in every dimension.",
        ));
    }
    let shape_o = s2.clone();
    let (lhs, kernel_operand) = if swap {
        (CoreIrValue::clone(&b), CoreIrValue::clone(&a))
    } else {
        (CoreIrValue::clone(&a), CoreIrValue::clone(&b))
    };
    let kernel_shape = host_shape(&kernel_operand)?;
    // Correlation is convolution with `flip(conj(in2))`; `conv_general_dilated` computes
    // correlation, so the kernel is flipped (and conjugated for correlate) exactly once.
    // `conv_general_dilated` computes correlation, so the kernel is flipped here; `correlate`
    // pre-flips the conjugated kernel, which is exactly Python's `convolve(in1, flip(conj(in2)))`.
    let kernel = flip_all(&kernel_operand)?;
    let padding: Vec<(isize, isize)> = match mode {
        "valid" => vec![(0, 0); kernel_shape.len()],
        "same" => kernel_shape
            .iter()
            .zip(shape_o.iter())
            .map(|(s, s_o)| {
                let lo = *s as isize - 1 - ((*s_o as isize - 1) / 2);
                let hi = *s as isize - *s_o as isize + ((*s_o as isize - 1) / 2);
                (lo, hi)
            })
            .collect(),
        _ => kernel_shape
            .iter()
            .map(|s| (*s as isize - 1, *s as isize - 1))
            .collect(),
    };
    let rank = kernel_shape.len();
    let lhs_shape = host_shape(&lhs)?;
    let mut lhs_batched = vec![1isize, 1];
    lhs_batched.extend(lhs_shape.iter().map(|&d| d as isize));
    let mut kernel_batched = vec![1isize, 1];
    kernel_batched.extend(kernel_shape.iter().map(|&d| d as isize));
    let lhs_nchw = crate::_src::numpy::lax_numpy::reshape(&lhs, &lhs_batched)?;
    let kernel_nchw = crate::_src::numpy::lax_numpy::reshape(&kernel, &kernel_batched)?;
    let strides = vec![1usize; rank];
    let out = crate::_src::lax::convolution::conv_general_dilated(
        &lhs_nchw,
        &kernel_nchw,
        &strides,
        &crate::_src::lax::convolution::PaddingSpec::Explicit(&padding),
        None,
        None,
        None,
        1,
        1,
        None,
    )?;
    let out_shape = host_shape(&out)?;
    let squeezed: Vec<isize> = out_shape[2..].iter().map(|&d| d as isize).collect();
    crate::_src::numpy::lax_numpy::reshape(&out, &squeezed)
}

/// `(0,)` / `(3, 4)` — Python's `tuple.__repr__` for a shape.
fn python_tuple(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_string(),
        [only] => format!("({only},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn flip_all(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(x)?.len();
    let dims: Vec<usize> = (0..rank).collect();
    crate::_src::lax::lax::rev(x, &dims)
}


/// Promote both operands to the common inexact dtype (Python's `promote_dtypes_inexact`).
fn promote_inexact_pair(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let cfg = crate::_src::abstract_arrays::dtype_config();
    let lhs_dt = crate::_src::numpy::lax_numpy::value_dtype(lhs)?;
    let rhs_dt = crate::_src::numpy::lax_numpy::value_dtype(rhs)?;
    let dt = crate::_src::dtypes::canonicalize_dtype(
        &cfg,
        crate::_src::dtypes::to_inexact_dtype(lhs_dt.max(rhs_dt)),
    );
    Ok((
        crate::_src::numpy::lax_numpy::astype(lhs, dt)?,
        crate::_src::numpy::lax_numpy::astype(rhs, dt)?,
    ))
}

/// `jax.scipy.signal.convolve` (N-D host arrays).
pub fn convolve<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    in1: &A,
    in2: &B,
    mode: &str,
) -> A::Output {
    A::finish((|| convolve_nd(&in1.core_value()?, &in2.core_value()?, mode))())
}

/// `jax.scipy.signal.correlate` (N-D host arrays).
pub fn correlate<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    in1: &A,
    in2: &B,
    mode: &str,
) -> A::Output {
    A::finish((|| {
        let a = in1.core_value()?;
        let b = in2.core_value()?;
        let kernel = flip_all(&crate::_src::numpy::ufuncs::conj(&b)?)?;
        convolve_nd(&a, &kernel, mode)
    })())
}

/// Linearly detrends a 1-D slice by subtracting its ordinary least-squares line.
pub fn detrend_linear(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n <= 1 {
        return vec![0.0; n];
    }
    let nf = n as f64;
    let mean_x = 0.5 * (nf - 1.0);
    let mean_y = y.iter().sum::<f64>() / nf;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &yi) in y.iter().enumerate() {
        let dx = i as f64 - mean_x;
        num += dx * (yi - mean_y);
        den += dx * dx;
    }
    let slope = if den == 0.0 { 0.0 } else { num / den };
    let intercept = mean_y - slope * mean_x;
    y.iter()
        .enumerate()
        .map(|(i, &yi)| yi - (intercept + slope * i as f64))
        .collect()
}

/// Symmetric Hann window of length `m`.
pub fn hann_window(m: usize) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let denom = (m - 1) as f64;
    (0..m)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / denom).cos())
        .collect()
}

/// Symmetric Hamming window of length `m`.
pub fn hamming_window(m: usize) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let denom = (m - 1) as f64;
    (0..m)
        .map(|n| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / denom).cos())
        .collect()
}

/// Symmetric Blackman window of length `m`.
pub fn blackman_window(m: usize) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let denom = (m - 1) as f64;
    (0..m)
        .map(|n| {
            let t = 2.0 * std::f64::consts::PI * n as f64 / denom;
            0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos()
        })
        .collect()
}

/// Public definitions in the pinned upstream signal module.
pub const SRC_SIGNAL_PUBLIC_EXPORTS: &[&str] = &[
    "fftconvolve",
    "convolve",
    "convolve2d",
    "correlate",
    "correlate2d",
    "detrend",
    "odd_ext",
    "stft",
    "csd",
    "welch",
    "istft",
];

pub fn has_signal_export(name: &str) -> bool {
    SRC_SIGNAL_PUBLIC_EXPORTS.contains(&name)
}

pub fn is_valid_signal_mode(mode: &str) -> bool {
    matches!(mode, "full" | "same" | "valid")
}

pub fn is_valid_signal_method(method: &str) -> bool {
    matches!(method, "auto" | "direct" | "fft")
}
