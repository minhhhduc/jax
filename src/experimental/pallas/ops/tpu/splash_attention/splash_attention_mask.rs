//! Exact translation of `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_mask.py`
//! (mask generators and bitwise composition helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "splash_attention_mask";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn mask_len(shape: (usize, usize)) -> Result<usize, CoreIrError> {
    shape
        .0
        .checked_mul(shape.1)
        .ok_or_else(|| overflow_error("attention mask shape is too large"))
}

/// Source `make_causal_mask((q_seq_len, kv_seq_len), offset)` returning row-major `Vec<bool>`.
pub fn make_causal_mask(shape: (usize, usize), offset: isize) -> Result<Vec<bool>, CoreIrError> {
    let (q_len, kv_len) = shape;
    let mut out = Vec::with_capacity(mask_len(shape)?);
    for q in 0..q_len {
        for kv in 0..kv_len {
            out.push((q as isize) + offset >= (kv as isize));
        }
    }
    Ok(out)
}

/// Source `make_local_attention_mask((q_seq_len, kv_seq_len), (left, right), offset)`.
pub fn make_local_attention_mask(
    shape: (usize, usize),
    window_size: (Option<isize>, Option<isize>),
    offset: isize,
) -> Result<Vec<bool>, CoreIrError> {
    let (q_len, kv_len) = shape;
    let (left, right) = window_size;
    let mut out = Vec::with_capacity(mask_len(shape)?);
    for q in 0..q_len {
        let q_i = q as isize;
        for kv in 0..kv_len {
            let kv_i = kv as isize;
            let mut ok = true;
            if let Some(l) = left {
                ok &= q_i - l + offset <= kv_i;
            }
            if let Some(r) = right {
                ok &= q_i + r + offset >= kv_i;
            }
            out.push(ok);
        }
    }
    Ok(out)
}

/// Source `make_chunk_attention_mask((q_seq_len, kv_seq_len), chunk_size)`.
pub fn make_chunk_attention_mask(
    shape: (usize, usize),
    chunk_size: usize,
) -> Result<Vec<bool>, CoreIrError> {
    if chunk_size == 0 {
        return Err(value_error("chunk_size must be positive"));
    }
    let (q_len, kv_len) = shape;
    let mut out = Vec::with_capacity(mask_len(shape)?);
    for q in 0..q_len {
        for kv in 0..kv_len {
            let same_chunk = (q / chunk_size) == (kv / chunk_size);
            out.push(same_chunk && q >= kv);
        }
    }
    Ok(out)
}

/// Elementwise logical OR of two equal-shape masks.
pub fn mask_or(left: &[bool], right: &[bool]) -> Result<Vec<bool>, CoreIrError> {
    if left.len() != right.len() {
        return Err(value_error("Masks must have the same shape"));
    }
    Ok(left.iter().zip(right).map(|(&a, &b)| a || b).collect())
}

/// Elementwise logical AND of two equal-shape masks.
pub fn mask_and(left: &[bool], right: &[bool]) -> Result<Vec<bool>, CoreIrError> {
    if left.len() != right.len() {
        return Err(value_error("Masks must have the same shape"));
    }
    Ok(left.iter().zip(right).map(|(&a, &b)| a && b).collect())
}
