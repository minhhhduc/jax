//! Port of `jax/_src/ops/scatter.py` (1-D scatter update/add/sub/mul/max/min).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterOp {
    Update,
    Add,
    Sub,
    Mul,
    Max,
    Min,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GatherScatterMode {
    Clip,
    FillOrDrop,
    PromiseInBounds,
}

impl GatherScatterMode {
    pub fn from_str(value: &str) -> Result<Self, CoreIrError> {
        match value {
            "clip" => Ok(Self::Clip),
            "fill" | "drop" | "fill-or-drop" => Ok(Self::FillOrDrop),
            "promise-in-bounds" => Ok(Self::PromiseInBounds),
            other => Err(value_error(format!("unknown gather/scatter mode {other:?}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterContract {
    pub op: ScatterOp,
    pub indices_are_sorted: bool,
    pub unique_indices: bool,
    pub mode: GatherScatterMode,
}

impl ScatterContract {
    pub fn new(
        op: ScatterOp,
        indices_are_sorted: bool,
        unique_indices: bool,
        mode: Option<&str>,
    ) -> Result<Self, CoreIrError> {
        Ok(Self {
            op,
            indices_are_sorted,
            unique_indices,
            mode: mode.map(GatherScatterMode::from_str).transpose()?.unwrap_or(
                GatherScatterMode::FillOrDrop,
            ),
        })
    }
}

fn check_len(indices: &[usize], updates: &[f64]) -> Result<(), CoreIrError> {
    if indices.len() != updates.len() {
        Err(type_error("indices and updates must have the same length"))
    } else {
        Ok(())
    }
}

fn scatter_1d(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
    contract: ScatterContract,
) -> Result<Vec<f64>, CoreIrError> {
    check_len(indices, updates)?;
    let mut out = target.to_vec();
    if out.is_empty() {
        return Ok(out);
    }
    for (&idx, &val) in indices.iter().zip(updates.iter()) {
        let index = match contract.mode {
            GatherScatterMode::Clip => Some(idx.min(out.len().saturating_sub(1))),
            GatherScatterMode::FillOrDrop => (idx < out.len()).then_some(idx),
            GatherScatterMode::PromiseInBounds => {
                if idx >= out.len() {
                    return Err(value_error(format!(
                        "scatter index {idx} is out of bounds for operand of length {}",
                        out.len()
                    )));
                }
                Some(idx)
            }
        };
        if let Some(index) = index {
            let slot = &mut out[index];
            match contract.op {
                ScatterOp::Update => *slot = val,
                ScatterOp::Add => *slot += val,
                ScatterOp::Sub => *slot -= val,
                ScatterOp::Mul => *slot *= val,
                ScatterOp::Max => *slot = slot.max(val),
                ScatterOp::Min => *slot = slot.min(val),
            }
        }
    }
    Ok(out)
}

pub fn scatter_update_1d(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    scatter_1d(
        target,
        indices,
        updates,
        ScatterContract::new(ScatterOp::Update, false, false, None)?,
    )
}

pub fn scatter_update_1d_with_options(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
    op: ScatterOp,
    indices_are_sorted: bool,
    unique_indices: bool,
    mode: Option<&str>,
) -> Result<Vec<f64>, CoreIrError> {
    scatter_1d(
        target,
        indices,
        updates,
        ScatterContract::new(op, indices_are_sorted, unique_indices, mode)?,
    )
}

pub fn scatter_add_1d(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    scatter_update_1d_with_options(target, indices, updates, ScatterOp::Add, false, false, None)
}

pub fn scatter_sub_1d(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    scatter_update_1d_with_options(target, indices, updates, ScatterOp::Sub, false, false, None)
}

pub fn scatter_mul_1d(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    scatter_update_1d_with_options(target, indices, updates, ScatterOp::Mul, false, false, None)
}

pub fn scatter_max_1d(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    scatter_update_1d_with_options(target, indices, updates, ScatterOp::Max, false, false, None)
}

pub fn scatter_min_1d(
    target: &[f64],
    indices: &[usize],
    updates: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    scatter_update_1d_with_options(target, indices, updates, ScatterOp::Min, false, false, None)
}

fn segment_update_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
    identity: f64,
    combine: impl Fn(f64, f64) -> f64,
) -> Result<Vec<f64>, CoreIrError> {
    check_len(segment_ids, data)?;
    let segments = match num_segments {
        Some(value) => value,
        None => segment_ids
            .iter()
            .copied()
            .max()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| value_error("num_segments is required for empty segment_ids"))?,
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
) -> Result<Vec<f64>, CoreIrError> {
    segment_update_1d(data, segment_ids, num_segments, 0.0, |current, value| {
        current + value
    })
}

/// `jax.ops.segment_prod` for one-dimensional host values.
pub fn segment_prod_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
) -> Result<Vec<f64>, CoreIrError> {
    segment_update_1d(data, segment_ids, num_segments, 1.0, |current, value| {
        current * value
    })
}

/// `jax.ops.segment_max` for one-dimensional host values.
pub fn segment_max_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
) -> Result<Vec<f64>, CoreIrError> {
    segment_update_1d(data, segment_ids, num_segments, f64::NEG_INFINITY, f64::max)
}

/// `jax.ops.segment_min` for one-dimensional host values.
pub fn segment_min_1d(
    data: &[f64],
    segment_ids: &[usize],
    num_segments: Option<usize>,
) -> Result<Vec<f64>, CoreIrError> {
    segment_update_1d(data, segment_ids, num_segments, f64::INFINITY, f64::min)
}

/// Contract-preserving segment update for signed source indices and modes.
pub fn segment_update_1d_with_options(
    data: &[f64],
    segment_ids: &[isize],
    num_segments: Option<usize>,
    op: ScatterOp,
    mode: Option<&str>,
    bucket_size: Option<usize>,
) -> Result<Vec<f64>, CoreIrError> {
    if data.len() != segment_ids.len() {
        return Err(type_error("data and segment_ids must have the same length"));
    }
    if bucket_size == Some(0) {
        return Err(value_error("bucket_size must be positive"));
    }
    let mode = mode
        .map(GatherScatterMode::from_str)
        .transpose()?
        .unwrap_or(GatherScatterMode::FillOrDrop);
    let segments = match num_segments {
        Some(value) => value,
        None => segment_ids
            .iter()
            .copied()
            .filter(|&value| value >= 0)
            .max()
            .and_then(|value| (value as usize).checked_add(1))
            .unwrap_or(0),
    };
    let identity = match op {
        ScatterOp::Add | ScatterOp::Update | ScatterOp::Sub => 0.0,
        ScatterOp::Mul => 1.0,
        ScatterOp::Max => f64::NEG_INFINITY,
        ScatterOp::Min => f64::INFINITY,
    };
    let mut out = vec![identity; segments];
    for (&segment, &value) in segment_ids.iter().zip(data) {
        let index = match mode {
            GatherScatterMode::Clip => {
                if segments == 0 {
                    None
                } else {
                    Some(segment.clamp(0, segments as isize - 1) as usize)
                }
            }
            GatherScatterMode::FillOrDrop => (segment >= 0 && (segment as usize) < segments)
                .then_some(segment as usize),
            GatherScatterMode::PromiseInBounds => {
                if segment < 0 || (segment as usize) >= segments {
                    return Err(value_error(format!(
                        "segment id {segment} is out of bounds for {segments} segments"
                    )));
                }
                Some(segment as usize)
            }
        };
        if let Some(index) = index {
            out[index] = match op {
                ScatterOp::Update => value,
                ScatterOp::Add => out[index] + value,
                ScatterOp::Sub => out[index] - value,
                ScatterOp::Mul => out[index] * value,
                ScatterOp::Max => out[index].max(value),
                ScatterOp::Min => out[index].min(value),
            };
        }
    }
    Ok(out)
}
