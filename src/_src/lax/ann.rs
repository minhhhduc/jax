//! Port of `jax/_src/lax/ann.py` (`approx_top_k` / exact top-k host helper).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Return `(top_k_values, top_k_indices)` in descending order along a 1-D slice.
pub fn top_k(operand: &[f64], k: usize) -> Result<(Vec<f64>, Vec<usize>), CoreIrError> {
    if k > operand.len() {
        return Err(value_error(format!(
            "k={k} is larger than operand length {}",
            operand.len()
        )));
    }
    let mut pairs: Vec<(usize, f64)> = operand.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(k);
    let values = pairs.iter().map(|&(_, v)| v).collect();
    let indices = pairs.iter().map(|&(i, _)| i).collect();
    Ok((values, indices))
}

/// Exact host implementation of `approx_max_k` (descending order).
pub fn approx_max_k(operand: &[f64], k: usize) -> Result<(Vec<f64>, Vec<usize>), CoreIrError> {
    top_k(operand, k)
}

/// Exact host implementation of `approx_min_k` (ascending order).
pub fn approx_min_k(operand: &[f64], k: usize) -> Result<(Vec<f64>, Vec<usize>), CoreIrError> {
    if k > operand.len() {
        return Err(value_error(format!(
            "k={k} is larger than operand length {}",
            operand.len()
        )));
    }
    let mut pairs: Vec<(usize, f64)> = operand.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(k);
    let values = pairs.iter().map(|&(_, v)| v).collect();
    let indices = pairs.iter().map(|&(i, _)| i).collect();
    Ok((values, indices))
}
