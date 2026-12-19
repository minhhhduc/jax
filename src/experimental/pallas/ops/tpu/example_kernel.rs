//! Exact translation of `jax/experimental/pallas/ops/tpu/example_kernel.py`.

pub const KERNEL_NAME: &str = "example_kernel";

/// Exact translation of `double_kernel(x_ref, y_ref)`.
pub fn double_kernel(x_ref: &[f64], y_ref: &mut [f64]) {
    assert_eq!(x_ref.len(), y_ref.len());
    for (y, &x) in y_ref.iter_mut().zip(x_ref.iter()) {
        *y = x * 2.0;
    }
}

/// Exact translation of `double(x)`.
pub fn double(x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    double_kernel(x, &mut y);
    y
}
