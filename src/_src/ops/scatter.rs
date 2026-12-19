//! Port of `jax/_src/ops/scatter.py` (1-D scatter update/add/sub/mul/max/min).

fn check_len(indices: &[usize], updates: &[f64]) -> Result<(), &'static str> {
    if indices.len() != updates.len() {
        Err("indices and updates must have the same length")
    } else {
        Ok(())
    }
}

pub fn scatter_update_1d(target: &[f64], indices: &[usize], updates: &[f64]) -> Result<Vec<f64>, &'static str> {
    check_len(indices, updates)?;
    let mut out = target.to_vec();
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        if let Some(slot) = out.get_mut(idx) {
            *slot = val;
        }
    }
    Ok(out)
}

pub fn scatter_add_1d(target: &[f64], indices: &[usize], updates: &[f64]) -> Result<Vec<f64>, &'static str> {
    check_len(indices, updates)?;
    let mut out = target.to_vec();
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        if let Some(slot) = out.get_mut(idx) {
            *slot += val;
        }
    }
    Ok(out)
}

pub fn scatter_sub_1d(target: &[f64], indices: &[usize], updates: &[f64]) -> Result<Vec<f64>, &'static str> {
    check_len(indices, updates)?;
    let mut out = target.to_vec();
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        if let Some(slot) = out.get_mut(idx) {
            *slot -= val;
        }
    }
    Ok(out)
}

pub fn scatter_mul_1d(target: &[f64], indices: &[usize], updates: &[f64]) -> Result<Vec<f64>, &'static str> {
    check_len(indices, updates)?;
    let mut out = target.to_vec();
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        if let Some(slot) = out.get_mut(idx) {
            *slot *= val;
        }
    }
    Ok(out)
}

pub fn scatter_max_1d(target: &[f64], indices: &[usize], updates: &[f64]) -> Result<Vec<f64>, &'static str> {
    check_len(indices, updates)?;
    let mut out = target.to_vec();
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        if let Some(slot) = out.get_mut(idx) {
            *slot = slot.max(val);
        }
    }
    Ok(out)
}

pub fn scatter_min_1d(target: &[f64], indices: &[usize], updates: &[f64]) -> Result<Vec<f64>, &'static str> {
    check_len(indices, updates)?;
    let mut out = target.to_vec();
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        if let Some(slot) = out.get_mut(idx) {
            *slot = slot.min(val);
        }
    }
    Ok(out)
}
