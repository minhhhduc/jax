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

fn segment_update_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
    identity: f64,
    combine: impl Fn(f64, f64) -> f64,
) -> Result<Vec<f64>, &'static str> {
    check_len(segment_ids, data)?;
    let segments = match num_segments {
        Some(value) => value,
        None => segment_ids
            .iter()
            .copied()
            .max()
            .and_then(|value| value.checked_add(1))
            .ok_or("num_segments is required for empty segment_ids")?,
    };
    let mut out = vec![identity; segments];
    for (&segment, &value) in segment_ids.iter().zip(data) {
        if segment < segments {
            out[segment] = combine(out[segment], value);
        }
    }
    Ok(out)
}

/// `jax.ops.segment_sum` for one-dimensional host values.
pub fn segment_sum_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
) -> Result<Vec<f64>, &'static str> {
    segment_update_1d(data, segment_ids, num_segments, 0.0, |current, value| {
        current + value
    })
}

/// `jax.ops.segment_prod` for one-dimensional host values.
pub fn segment_prod_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
) -> Result<Vec<f64>, &'static str> {
    segment_update_1d(data, segment_ids, num_segments, 1.0, |current, value| {
        current * value
    })
}

/// `jax.ops.segment_max` for one-dimensional host values.
pub fn segment_max_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
) -> Result<Vec<f64>, &'static str> {
    segment_update_1d(data, segment_ids, num_segments, f64::NEG_INFINITY, f64::max)
}

/// `jax.ops.segment_min` for one-dimensional host values.
pub fn segment_min_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
) -> Result<Vec<f64>, &'static str> {
    segment_update_1d(data, segment_ids, num_segments, f64::INFINITY, f64::min)
}
