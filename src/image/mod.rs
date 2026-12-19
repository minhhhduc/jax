//! Public `jax.image` namespace (`ResizeMethod`, 1-D/2-D `resize`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Resizing interpolation method mirroring `jax.image.ResizeMethod`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ResizeMethod {
    Nearest,
    Linear,
    Bilinear,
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
    let in_len = input.len();
    let scale = in_len as f64 / out_len as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let coord = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, (in_len - 1) as f64);
        match method {
            ResizeMethod::Nearest => out.push(input[coord.round() as usize]),
            ResizeMethod::Linear | ResizeMethod::Bilinear => {
                let lo = coord.floor() as usize;
                let hi = (lo + 1).min(in_len - 1);
                let frac = coord - lo as f64;
                out.push(input[lo] * (1.0 - frac) + input[hi] * frac);
            }
        }
    }
    Ok(out)
}
