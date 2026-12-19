//! Port of `jax/_src/tpu/linalg/stack.py`.

/// Stacks row-major matrices along axis 0 into a flat buffer.
pub fn stack_flat(slices: &[&[f64]]) -> Vec<f64> {
    let mut out = Vec::new();
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}
