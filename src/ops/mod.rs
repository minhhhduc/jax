//! Public `jax.ops` namespace (segment reductions over host slices).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Names exported by the baseline `jax.ops` facade.
pub const OPS_PUBLIC_EXPORTS: &[&str] = &[
    "segment_sum",
    "segment_prod",
    "segment_min",
    "segment_max",
];

pub fn has_ops_export(name: &str) -> bool {
    OPS_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn validate_segments(data: &[f64], segment_ids: &[isize], num_segments: usize) -> Result<(), CoreIrError> {
    if data.len() != segment_ids.len() {
        return Err(value_error(format!(
            "data length {} does not match segment_ids length {}",
            data.len(),
            segment_ids.len()
        )));
    }
    let _ = num_segments;
    Ok(())
}

/// `jax.ops.segment_sum`.
pub fn segment_sum(
    data: &[f64],
    segment_ids: &[isize],
    num_segments: usize,
) -> Result<Vec<f64>, CoreIrError> {
    validate_segments(data, segment_ids, num_segments)?;
    let mut out = vec![0.0; num_segments];
    for (&val, &id) in data.iter().zip(segment_ids.iter()) {
        if id >= 0 && (id as usize) < num_segments {
            out[id as usize] += val;
        }
    }
    Ok(out)
}

/// `jax.ops.segment_prod`.
pub fn segment_prod(
    data: &[f64],
    segment_ids: &[isize],
    num_segments: usize,
) -> Result<Vec<f64>, CoreIrError> {
    validate_segments(data, segment_ids, num_segments)?;
    let mut out = vec![1.0; num_segments];
    for (&val, &id) in data.iter().zip(segment_ids.iter()) {
        if id >= 0 && (id as usize) < num_segments {
            out[id as usize] *= val;
        }
    }
    Ok(out)
}

/// `jax.ops.segment_max`.
pub fn segment_max(
    data: &[f64],
    segment_ids: &[isize],
    num_segments: usize,
) -> Result<Vec<f64>, CoreIrError> {
    validate_segments(data, segment_ids, num_segments)?;
    let mut out = vec![f64::NEG_INFINITY; num_segments];
    for (&val, &id) in data.iter().zip(segment_ids.iter()) {
        if id >= 0 && (id as usize) < num_segments {
            let slot = &mut out[id as usize];
            if val.is_nan() || slot.is_nan() {
                *slot = f64::NAN;
            } else if val > *slot {
                *slot = val;
            }
        }
    }
    Ok(out)
}

/// `jax.ops.segment_min`.
pub fn segment_min(
    data: &[f64],
    segment_ids: &[isize],
    num_segments: usize,
) -> Result<Vec<f64>, CoreIrError> {
    validate_segments(data, segment_ids, num_segments)?;
    let mut out = vec![f64::INFINITY; num_segments];
    for (&val, &id) in data.iter().zip(segment_ids.iter()) {
        if id >= 0 && (id as usize) < num_segments {
            let slot = &mut out[id as usize];
            if val.is_nan() || slot.is_nan() {
                *slot = f64::NAN;
            } else if val < *slot {
                *slot = val;
            }
        }
    }
    Ok(out)
}
