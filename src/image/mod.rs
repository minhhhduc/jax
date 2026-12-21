//! Public `jax.image` namespace (`ResizeMethod`, 1-D/2-D `resize`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Names exported by the baseline `jax.image` facade.
pub const IMAGE_PUBLIC_EXPORTS: &[&str] = &["resize", "ResizeMethod", "scale_and_translate"];

pub fn has_image_export(name: &str) -> bool {
    IMAGE_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Resizing interpolation method mirroring `jax.image.ResizeMethod`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ResizeMethod {
    Nearest,
    Linear,
    Bilinear,
    Lanczos3,
    Lanczos5,
    Cubic,
    CubicPytorch,
    Area,
}

impl ResizeMethod {
    /// Parse the aliases accepted by `jax.image.ResizeMethod.from_string`.
    pub fn from_str(value: &str) -> Result<Self, CoreIrError> {
        match value {
            "nearest" => Ok(Self::Nearest),
            "linear" | "bilinear" | "trilinear" | "triangle" => Ok(Self::Linear),
            "lanczos3" => Ok(Self::Lanczos3),
            "lanczos5" => Ok(Self::Lanczos5),
            "cubic" | "bicubic" | "tricubic" => Ok(Self::Cubic),
            "cubic-pytorch" | "bicubic-pytorch" => Ok(Self::CubicPytorch),
            "area" => Ok(Self::Area),
            other => Err(value_error(format!("Unknown resize method \"{other}\""))),
        }
    }
}

/// Resize a 1-D slice to `out_len` using half-pixel-aligned coordinate mapping.
pub fn resize_1d(
    input: &[f64],
    out_len: usize,
    method: ResizeMethod,
) -> Result<Vec<f64>, CoreIrError> {
    if input.is_empty() && out_len > 0 {
        return Err(value_error("cannot resize empty input to non-zero length"));
    }
    if out_len == 0 {
        return Ok(Vec::new());
    }
    resize_1d_with_options(input, out_len, method, true)
}

/// Resize with the source antialias switch. `CubicPytorch` uses edge padding
/// only when antialiasing is disabled, matching `scale.py`.
pub fn resize_1d_with_options(
    input: &[f64],
    out_len: usize,
    method: ResizeMethod,
    antialias: bool,
) -> Result<Vec<f64>, CoreIrError> {
    if input.is_empty() && out_len > 0 {
        return Err(value_error("cannot resize empty input to non-zero length"));
    }
    if out_len == 0 {
        return Ok(Vec::new());
    }
    let method = if method == ResizeMethod::CubicPytorch && antialias {
        ResizeMethod::Cubic
    } else {
        method
    };
    if method == ResizeMethod::Nearest {
        return Ok(resample_1d(input, out_len, |i| {
            let scale = input.len() as f64 / out_len as f64;
            let position = ((i as f64 + 0.5) * scale).floor();
            input[(position as usize).min(input.len() - 1)]
        }));
    }
    let scale = input.len() as f64 / out_len as f64;
    if method == ResizeMethod::Area {
        return Ok((0..out_len)
            .map(|i| {
                let left = i as f64 * scale;
                let right = (i + 1) as f64 * scale;
                let first = left.floor() as usize;
                let last = right.ceil() as usize;
                let mut total = 0.0;
                for j in first..last.min(input.len()) {
                    let overlap = (right.min(j as f64 + 1.0) - left.max(j as f64)).max(0.0);
                    total += input[j] * overlap;
                }
                total / scale
            })
            .collect());
    }
    let radius = match method {
        ResizeMethod::Linear | ResizeMethod::Bilinear => 1.0,
        ResizeMethod::Lanczos3 => 3.0,
        ResizeMethod::Lanczos5 => 5.0,
        ResizeMethod::Cubic | ResizeMethod::CubicPytorch => 2.0,
        ResizeMethod::Nearest | ResizeMethod::Area => unreachable!(),
    };
    let kernel_scale = if antialias { scale.max(1.0) } else { 1.0 };
    let edge_padding = method == ResizeMethod::CubicPytorch && !antialias;
    Ok((0..out_len)
        .map(|i| {
            let position = (i as f64 + 0.5) * scale - 0.5;
            let support = radius * kernel_scale;
            let first = (position - support).floor() as isize;
            let last = (position + support).ceil() as isize;
            let mut total = 0.0;
            let mut weight_sum = 0.0;
            for index in first..=last {
                let distance = (index as f64 - position).abs() / kernel_scale;
                let weight = kernel_weight(method, distance);
                if weight == 0.0 {
                    continue;
                }
                let source = if edge_padding {
                    index.clamp(0, input.len() as isize - 1) as usize
                } else if (0..input.len() as isize).contains(&index) {
                    index as usize
                } else {
                    continue;
                };
                total += input[source] * weight;
                weight_sum += weight;
            }
            if weight_sum == 0.0 { 0.0 } else { total / weight_sum }
        })
        .collect())
}

/// One-dimensional contract equivalent of `scale_and_translate`.
pub fn scale_and_translate_1d(
    input: &[f64],
    out_len: usize,
    scale: f64,
    translation: f64,
    method: ResizeMethod,
    antialias: bool,
) -> Result<Vec<f64>, CoreIrError> {
    if method == ResizeMethod::Nearest {
        return Err(value_error(
            "Nearest neighbor resampling is not currently supported for scale_and_translate.",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(value_error("scale must be finite and greater than zero"));
    }
    if input.is_empty() && out_len > 0 {
        return Err(value_error("cannot resize empty input to non-zero length"));
    }
    let method = if method == ResizeMethod::CubicPytorch && antialias {
        ResizeMethod::Cubic
    } else {
        method
    };
    let kernel_scale = if antialias { (1.0 / scale).max(1.0) } else { 1.0 };
    let radius = match method {
        ResizeMethod::Linear | ResizeMethod::Bilinear => 1.0,
        ResizeMethod::Lanczos3 => 3.0,
        ResizeMethod::Lanczos5 => 5.0,
        ResizeMethod::Cubic | ResizeMethod::CubicPytorch => 2.0,
        ResizeMethod::Area => return resize_1d_with_options(input, out_len, method, antialias),
        ResizeMethod::Nearest => unreachable!(),
    };
    let edge_padding = method == ResizeMethod::CubicPytorch && !antialias;
    Ok((0..out_len)
        .map(|i| {
            let position = (i as f64 + 0.5) / scale - translation / scale - 0.5;
            let support = radius * kernel_scale;
            let first = (position - support).floor() as isize;
            let last = (position + support).ceil() as isize;
            let mut total = 0.0;
            let mut weight_sum = 0.0;
            for index in first..=last {
                let weight = kernel_weight(method, (index as f64 - position).abs() / kernel_scale);
                if weight == 0.0 {
                    continue;
                }
                let source = if edge_padding {
                    index.clamp(0, input.len() as isize - 1) as usize
                } else if (0..input.len() as isize).contains(&index) {
                    index as usize
                } else {
                    continue;
                };
                total += input[source] * weight;
                weight_sum += weight;
            }
            if weight_sum == 0.0 { 0.0 } else { total / weight_sum }
        })
        .collect())
}

fn resample_1d<F>(input: &[f64], out_len: usize, sample: F) -> Vec<f64>
where
    F: Fn(usize) -> f64,
{
    (0..out_len).map(sample).collect()
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let pi_x = std::f64::consts::PI * x;
        pi_x.sin() / pi_x
    }
}

fn kernel_weight(method: ResizeMethod, distance: f64) -> f64 {
    match method {
        ResizeMethod::Linear | ResizeMethod::Bilinear => (1.0 - distance).max(0.0),
        ResizeMethod::Lanczos3 | ResizeMethod::Lanczos5 => {
            let radius = if method == ResizeMethod::Lanczos3 { 3.0 } else { 5.0 };
            if distance >= radius {
                0.0
            } else {
                sinc(distance) * sinc(distance / radius)
            }
        }
        ResizeMethod::Cubic | ResizeMethod::CubicPytorch => {
            let a = if method == ResizeMethod::CubicPytorch { -0.75 } else { -0.5 };
            if distance < 1.0 {
                ((a + 2.0) * distance - (a + 3.0)) * distance * distance + 1.0
            } else if distance < 2.0 {
                ((a * distance - 5.0 * a) * distance + 8.0 * a) * distance - 4.0 * a
            } else {
                0.0
            }
        }
        ResizeMethod::Nearest | ResizeMethod::Area => 0.0,
    }
}
