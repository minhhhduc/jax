//! Port of `jax/_src/numpy/index_tricks.py` (`r_`, `c_`, `mgrid`-style helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Concatenate 1-D slices end-to-end (mirrors `jnp.r_[a, b, ...]`).
pub fn r_concat(slices: &[&[f64]]) -> Vec<f64> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

/// Stack equal-length 1-D slices as columns of a row-major 2-D buffer
/// (mirrors `jnp.c_[a, b, ...]`). Returns `(data, rows, cols)`.
pub fn c_concat(columns: &[&[f64]]) -> Result<(Vec<f64>, usize, usize), CoreIrError> {
    if columns.is_empty() {
        return Ok((Vec::new(), 0, 0));
    }
    let rows = columns[0].len();
    let cols = columns.len();
    for (c, col) in columns.iter().enumerate() {
        if col.len() != rows {
            return Err(value_error(format!(
                "c_concat column {c} has length {}, expected {rows}",
                col.len()
            )));
        }
    }
    let size = rows
        .checked_mul(cols)
        .ok_or_else(|| value_error("c_concat output size overflows usize"))?;
    let mut out = vec![0.0; size];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = columns[c][r];
        }
    }
    Ok((out, rows, cols))
}

/// Generate a 1-D evenly spaced slice `[start, stop)` with `step`.
pub fn slice_range(start: f64, stop: f64, step: f64) -> Result<Vec<f64>, CoreIrError> {
    if !start.is_finite() || !stop.is_finite() || step == 0.0 || !step.is_finite() {
        return Err(value_error("slice bounds and step must be finite, with a non-zero step"));
    }
    let span = (stop - start) / step;
    if !span.is_finite() || span <= 0.0 {
        return Ok(Vec::new());
    }
    let count = span.ceil() as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let cur = start + (i as f64) * step;
        if (step > 0.0 && cur >= stop) || (step < 0.0 && cur <= stop) {
            break;
        }
        out.push(cur);
    }
    Ok(out)
}
