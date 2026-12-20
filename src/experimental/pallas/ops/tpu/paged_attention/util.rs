//! Exact translation of `jax/experimental/pallas/ops/tpu/paged_attention/util.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::ops::special::softmax;

pub const KERNEL_NAME: &str = "util";
pub const MASK_VALUE: f32 = -0.7 * f32::MAX;

fn assertion_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, msg))
}

fn overflow_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, msg))
}

fn zero_division_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ZeroDivisionError, msg))
}

fn checked_product(values: &[usize], what: &str) -> Result<usize, CoreIrError> {
    values.iter().copied().try_fold(1_usize, |acc, dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| overflow_error(format!("{what} exceeds host limits")))
    })
}

/// Reference grouped query attention with a single query per request.
///
/// Shapes:
/// - `queries`: `[batch_size, num_q_heads, head_dim]`
/// - `k_pages`: `[batch_size, num_kv_heads, max_seq_len, head_dim]`
/// - `v_pages`: `[batch_size, num_kv_heads, max_seq_len, head_dim]`
/// - `seq_lens`: `[batch_size]`
/// Returns `[batch_size, num_q_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn grouped_query_attention_reference(
    queries: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    seq_lens: &[i32],
    batch_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    soft_cap: Option<f32>,
) -> Result<Vec<f32>, CoreIrError> {
    if num_kv_heads == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(assertion_error("num_q_heads must be divisible by num_kv_heads"));
    }
    let query_len = checked_product(&[batch_size, num_q_heads, head_dim], "query shape")?;
    let page_len = checked_product(
        &[batch_size, num_kv_heads, max_seq_len, head_dim],
        "page shape",
    )?;
    if queries.len() != query_len {
        return Err(assertion_error("queries shape does not match its buffer"));
    }
    if k_pages.len() != page_len {
        return Err(assertion_error("k_pages shape does not match its buffer"));
    }
    if v_pages.len() != k_pages.len() {
        return Err(assertion_error("k_pages and v_pages must have the same shape"));
    }
    if seq_lens.len() != batch_size {
        return Err(assertion_error("seq_lens shape does not match batch_size"));
    }

    let num_groups = num_q_heads / num_kv_heads;
    let mut out = vec![0.0_f32; query_len];

    for b in 0..batch_size {
        let valid_len = seq_lens[b];
        for h in 0..num_kv_heads {
            let kv_base = (b * num_kv_heads + h) * max_seq_len * head_dim;
            for g in 0..num_groups {
                let q_head = h * num_groups + g;
                let q_base = (b * num_q_heads + q_head) * head_dim;
                let mut scores = Vec::with_capacity(max_seq_len);
                for t in 0..max_seq_len {
                    let k_base = kv_base + t * head_dim;
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += queries[q_base + d] as f64 * k_pages[k_base + d] as f64;
                    }
                    if let Some(cap) = soft_cap
                        && cap != 0.0
                    {
                        dot = (dot / cap as f64).tanh() * cap as f64;
                    }
                    if (t as i64) >= i64::from(valid_len) {
                        dot += MASK_VALUE as f64;
                    }
                    scores.push(dot);
                }
                let probs = softmax(&scores);
                let out_base = (b * num_q_heads + q_head) * head_dim;
                for t in 0..max_seq_len {
                    let p = probs[t] as f32;
                    let v_base = kv_base + t * head_dim;
                    for d in 0..head_dim {
                        out[out_base + d] += p * v_pages[v_base + d];
                    }
                }
            }
        }
    }
    Ok(out)
}
