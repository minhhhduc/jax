//! Port of `jax/_src/image/scale.py` (1-D linear resize kernel helper).

/// Linearly resizes a 1-D slice to `out_len` elements using align-corners-false sampling.
pub fn resize_linear_1d(input: &[f64], out_len: usize) -> Vec<f64> {
    if input.is_empty() || out_len == 0 {
        return Vec::new();
    }
    if input.len() == 1 {
        return vec![input[0]; out_len];
    }
    let scale = input.len() as f64 / out_len as f64;
    let max_idx = (input.len() - 1) as f64;
    (0..out_len)
        .map(|i| {
            let pos = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(input.len() - 1);
            let frac = pos - lo as f64;
            input[lo] * (1.0 - frac) + input[hi] * frac
        })
        .collect()
}
