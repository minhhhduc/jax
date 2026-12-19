//! Exact translation of `jax/experimental/pallas/ops/tpu/paged_attention/util.py`.

use crate::_src::ops::special::softmax;

pub const KERNEL_NAME: &str = "util";
pub const MASK_VALUE: f32 = -0.7 * f32::MAX;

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
) -> Vec<f32> {
    assert_eq!(num_q_heads % num_kv_heads, 0);
    assert_eq!(queries.len(), batch_size * num_q_heads * head_dim);
    assert_eq!(k_pages.len(), batch_size * num_kv_heads * max_seq_len * head_dim);
    assert_eq!(v_pages.len(), k_pages.len());
    assert_eq!(seq_lens.len(), batch_size);

    let num_groups = num_q_heads / num_kv_heads;
    let mut out = vec![0.0_f32; batch_size * num_q_heads * head_dim];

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
                    if (t as i32) >= valid_len {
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
    out
}
