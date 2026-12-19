//! Port of `jax/_src/lax/windowed_reductions.py` (windowed padding/shape helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Compute explicit `(pad_low, pad_high)` for `"VALID"` or `"SAME"` padding.
pub fn padtype_to_pads(
    in_shape: &[usize],
    window_shape: &[usize],
    window_strides: &[usize],
    padding: &str,
) -> Result<Vec<(usize, usize)>, CoreIrError> {
    let rank = in_shape.len();
    if window_shape.len() != rank || window_strides.len() != rank {
        return Err(value_error("in_shape, window_shape, and window_strides must have equal rank"));
    }
    match padding {
        "VALID" => Ok(vec![(0, 0); rank]),
        "SAME" => {
            let mut out = Vec::with_capacity(rank);
            for i in 0..rank {
                if window_strides[i] == 0 {
                    return Err(value_error("window stride must be positive"));
                }
                let out_dim = in_shape[i].div_ceil(window_strides[i]);
                let pad_needed = (out_dim.saturating_sub(1) * window_strides[i] + window_shape[i])
                    .saturating_sub(in_shape[i]);
                let pad_low = pad_needed / 2;
                let pad_high = pad_needed - pad_low;
                out.push((pad_low, pad_high));
            }
            Ok(out)
        }
        other => Err(value_error(format!(
            "unsupported padding {other:?}; expected 'VALID' or 'SAME'"
        ))),
    }
}
