//! Frontend contracts for `jax/_src/image/scale.py`.

use crate::_src::core::CoreIrError;

pub use crate::image::ResizeMethod;

/// Parse a source resize method and delegate the validated request to the
/// host resize boundary.
pub fn resize_1d_contract(
    input: &[f64],
    out_len: usize,
    method: &str,
    antialias: bool,
) -> Result<Vec<f64>, CoreIrError> {
    let method = ResizeMethod::from_str(method)?;
    crate::image::resize_1d_with_options(input, out_len, method, antialias)
}

/// Validate and execute the one-dimensional `scale_and_translate` contract.
pub fn scale_and_translate_1d_contract(
    input: &[f64],
    out_len: usize,
    scale: f64,
    translation: f64,
    method: &str,
    antialias: bool,
) -> Result<Vec<f64>, CoreIrError> {
    let method = ResizeMethod::from_str(method)?;
    crate::image::scale_and_translate_1d(input, out_len, scale, translation, method, antialias)
}

/// Linearly resizes a 1-D slice to `out_len` elements using align-corners-false sampling.
pub fn resize_linear_1d(input: &[f64], out_len: usize) -> Vec<f64> {
    if input.is_empty() || out_len == 0 {
        return Vec::new();
    }
    if input.len() == 1 {
        return vec![input[0]; out_len];
    }
    let scale = input.len() as f64 / out_len as f64;
    let max_idx = (input.len() - 1) as f64;
    (0..out_len)
        .map(|i| {
            let pos = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(input.len() - 1);
            let frac = pos - lo as f64;
            input[lo] * (1.0 - frac) + input[hi] * frac
        })
        .collect()
}

/// Nearest-neighbor 1-D resize using align-corners-false sampling.
pub fn resize_nearest_1d(input: &[f64], out_len: usize) -> Vec<f64> {
    if input.is_empty() || out_len == 0 {
        return Vec::new();
    }
    let scale = input.len() as f64 / out_len as f64;
    let max_idx = input.len() - 1;
    (0..out_len)
        .map(|i| {
            let idx = (((i as f64 + 0.5) * scale).floor() as isize).clamp(0, max_idx as isize);
            input[idx as usize]
        })
        .collect()
}

/// Bilinear 2-D resize on row-major `(h, w)` input to `(out_h, out_w)`.
pub fn resize_bilinear_2d(
    input: &[f64],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f64> {
    if input.len() != in_h * in_w || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return Vec::new();
    }
    let scale_y = in_h as f64 / out_h as f64;
    let scale_x = in_w as f64 / out_w as f64;
    let mut out = Vec::with_capacity(out_h * out_w);
    for oy in 0..out_h {
        let py = ((oy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (in_h - 1) as f64);
        let y0 = py.floor() as usize;
        let y1 = (y0 + 1).min(in_h - 1);
        let fy = py - y0 as f64;
        for ox in 0..out_w {
            let px = ((ox as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (in_w - 1) as f64);
            let x0 = px.floor() as usize;
            let x1 = (x0 + 1).min(in_w - 1);
            let fx = px - x0 as f64;
            let top = input[y0 * in_w + x0] * (1.0 - fx) + input[y0 * in_w + x1] * fx;
            let bot = input[y1 * in_w + x0] * (1.0 - fx) + input[y1 * in_w + x1] * fx;
            out.push(top * (1.0 - fy) + bot * fy);
        }
    }
    out
}
