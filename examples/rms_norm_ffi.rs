//! Python-free Rust port of `examples/ffi/src/jax_ffi_example/rms_norm.py`.

/// Computes RMS normalization `x / sqrt(mean(x^2) + eps)` over a 1-D slice.
pub fn rms_norm(x: &[f64], eps: f64) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / x.len() as f64;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter().map(|&v| v * inv_rms).collect()
}

fn main() {
    let y = rms_norm(&[1.0, 2.0, 3.0, 4.0], 1e-5);
    println!("rms_norm: {y:?}");
}
