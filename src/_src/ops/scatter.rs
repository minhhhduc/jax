//! Port of `jax/_src/ops/scatter.py` (1-D scatter-add helper).

/// Adds each `(index, value)` update into a cloned copy of `target`.
pub fn scatter_add_1d(target: &[f64], indices: &[usize], updates: &[f64]) -> Result<Vec<f64>, &'static str> {
    if indices.len() != updates.len() {
        return Err("indices and updates must have the same length");
    }
    let mut out = target.to_vec();
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        if let Some(slot) = out.get_mut(idx) {
            *slot += val;
        }
    }
    Ok(out)
}
