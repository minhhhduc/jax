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

/// Lazy mask specifications corresponding to the source `_ComputableMask`
/// subclasses. Evaluation remains a front-end operation over a requested
/// slice; no attention kernel is implemented here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputableMask {
    Causal {
        shape: (usize, usize),
        offset: isize,
    },
    ChunkedCausal {
        shape: (usize, usize),
        chunk_size: usize,
    },
    Local {
        shape: (usize, usize),
        left: Option<isize>,
        right: Option<isize>,
        offset: isize,
    },
}

impl ComputableMask {
    pub fn causal(
        shape: (usize, usize),
        offset: isize,
        shard_count: usize,
    ) -> Result<Self, CoreIrError> {
        validate_computable_mask_shape(shape, shard_count)?;
        Ok(Self::Causal { shape, offset })
    }

    pub fn chunked_causal(
        shape: (usize, usize),
        chunk_size: usize,
        shard_count: usize,
    ) -> Result<Self, CoreIrError> {
        validate_computable_mask_shape(shape, shard_count)?;
        if chunk_size == 0 {
            return Err(value_error("chunk_size must be positive"));
        }
        Ok(Self::ChunkedCausal { shape, chunk_size })
    }

    pub fn local(
        shape: (usize, usize),
        window_size: (Option<isize>, Option<isize>),
        offset: isize,
        shard_count: usize,
    ) -> Result<Self, CoreIrError> {
        validate_computable_mask_shape(shape, shard_count)?;
        Ok(Self::Local {
            shape,
            left: window_size.0,
            right: window_size.1,
            offset,
        })
    }

    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Causal { shape, .. }
            | Self::ChunkedCausal { shape, .. }
            | Self::Local { shape, .. } => *shape,
        }
    }

    /// Evaluate a row-major slice `[q_start, q_end) x [kv_start, kv_end)`.
    pub fn slice(
        &self,
        q_range: std::ops::Range<usize>,
        kv_range: std::ops::Range<usize>,
    ) -> Result<Vec<bool>, CoreIrError> {
        let shape = self.shape();
        if q_range.start > q_range.end
            || q_range.end > shape.0
            || kv_range.start > kv_range.end
            || kv_range.end > shape.1
        {
            return Err(value_error("Mask slice is out of bounds"));
        }
        let output_len = q_range
            .end
            .checked_sub(q_range.start)
            .and_then(|rows| {
                kv_range
                    .end
                    .checked_sub(kv_range.start)
                    .and_then(|cols| rows.checked_mul(cols))
            })
            .ok_or_else(|| overflow_error("attention mask slice is too large"))?;
        let mut out = Vec::with_capacity(output_len);
        for q in q_range {
            for kv in kv_range.clone() {
                let q_i = q as i128;
                let kv_i = kv as i128;
                out.push(match self {
                    Self::Causal { offset, .. } => q_i + *offset as i128 >= kv_i,
                    Self::ChunkedCausal { chunk_size, .. } => {
                        q / chunk_size == kv / chunk_size && q >= kv
                    }
                    Self::Local {
                        left,
                        right,
                        offset,
                        ..
                    } => {
                        left.is_none_or(|value| q_i - value as i128 + *offset as i128 <= kv_i)
                            && right
                                .is_none_or(|value| q_i + value as i128 + *offset as i128 >= kv_i)
                    }
                });
            }
        }
        Ok(out)
    }
}

fn validate_computable_mask_shape(
    shape: (usize, usize),
    shard_count: usize,
) -> Result<(), CoreIrError> {
    if shard_count == 0 {
        return Err(value_error("shard_count must be positive"));
    }
    let divisor = shard_count
        .checked_mul(shard_count)
        .ok_or_else(|| overflow_error("shard count is too large"))?;
    if !shape.0.is_multiple_of(divisor) {
        return Err(value_error(format!(
            "Shard count squared ({divisor}) must divide Q seq_len ({}) evenly.",
            shape.0
        )));
    }
    Ok(())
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
