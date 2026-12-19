//! Port of `jax/_src/lax/scaled_dot.py` (scaled dot-product attention helper).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Compute single-head `dot_product_attention(q, k, v)` for 2-D `[seq, dim]`
/// matrices with optional causal masking.
pub fn dot_product_attention_2d(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    seq_q: usize,
    seq_kv: usize,
    dim_qk: usize,
    dim_v: usize,
    is_causal: bool,
) -> Result<Vec<f64>, CoreIrError> {
    if q.len() != seq_q * dim_qk || k.len() != seq_kv * dim_qk || v.len() != seq_kv * dim_v {
        return Err(value_error("incompatible shapes for dot_product_attention_2d"));
    }
    let scale = if dim_qk == 0 {
        1.0
    } else {
        1.0 / (dim_qk as f64).sqrt()
    };
    let mut out = vec![0.0; seq_q * dim_v];
    let mut logits = vec![0.0; seq_kv];
    for i in 0..seq_q {
        let mut max_logit = f64::NEG_INFINITY;
        for (j, slot) in logits.iter_mut().enumerate() {
            if is_causal && j > i {
                *slot = f64::NEG_INFINITY;
            } else {
                let mut sum = 0.0;
                for d in 0..dim_qk {
                    sum += q[i * dim_qk + d] * k[j * dim_qk + d];
                }
                *slot = sum * scale;
                if *slot > max_logit {
                    max_logit = *slot;
                }
            }
        }
        let exps: Vec<f64> = logits.iter().map(|l| (l - max_logit).exp()).collect();
        let norm: f64 = exps.iter().sum();
        for d in 0..dim_v {
            let mut acc = 0.0;
            for (j, &e) in exps.iter().enumerate() {
                acc += (e / norm) * v[j * dim_v + d];
            }
            out[i * dim_v + d] = acc;
        }
    }
    Ok(out)
}
