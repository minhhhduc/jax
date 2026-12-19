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
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = columns[c][r];
        }
    }
    Ok((out, rows, cols))
}

/// Generate a 1-D evenly spaced slice `[start, stop)` with `step`.
pub fn slice_range(start: f64, stop: f64, step: f64) -> Result<Vec<f64>, CoreIrError> {
    if step == 0.0 || !step.is_finite() {
        return Err(value_error("step must be a finite non-zero number"));
    }
    let mut out = Vec::new();
    let mut cur = start;
    if step > 0.0 {
        while cur < stop {
            out.push(cur);
            cur += step;
        }
    } else {
        while cur > stop {
            out.push(cur);
            cur += step;
        }
    }
    Ok(out)
}
