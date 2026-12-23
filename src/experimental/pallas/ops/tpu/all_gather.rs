//! Source translation of `jax/experimental/pallas/ops/tpu/all_gather.py`
//! (`get_neighbor` and bidirectional ring all-gather host simulation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "all_gather";

fn assertion_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, msg))
}

fn overflow_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, msg))
}

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn not_implemented_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllGatherContract {
    pub axis_name: String,
    pub axis_size: usize,
    pub shard_len: usize,
    pub memory_space: String,
    pub short_circuit: bool,
}

/// Validates the static arguments of source `all_gather` before the Pallas call.
pub fn validate_all_gather_contract(
    axis_names: &[&str],
    axis_size: usize,
    shard_len: usize,
    memory_space: &str,
) -> Result<AllGatherContract, CoreIrError> {
    let axis_name = match axis_names {
        [axis_name] => *axis_name,
        [] => return Err(value_error("axis_name must contain one axis")),
        _ => return Err(not_implemented_error("Only one axis supported.")),
    };
    if axis_name.is_empty() {
        return Err(value_error("axis_name must not be empty"));
    }
    if axis_size == 0 {
        return Err(assertion_error("axis_size must be positive"));
    }
    Ok(AllGatherContract {
        axis_name: axis_name.to_string(),
        axis_size,
        shard_len,
        memory_space: memory_space.to_string(),
        short_circuit: axis_size == 1,
    })
}

/// Exact translation of `get_neighbor`.
pub fn get_neighbor(idx: usize, axis_size: usize, direction: &str) -> Result<usize, CoreIrError> {
    if axis_size == 0 {
        return Err(assertion_error("axis_size must be positive"));
    }
    if idx >= axis_size {
        return Err(assertion_error("idx must be smaller than axis_size"));
    }
    if direction == "right" {
        Ok(idx.wrapping_add(1) % axis_size)
    } else if idx == 0 {
        if direction == "left" {
            Ok(axis_size - 1)
        } else {
            Err(value_error(format!("unknown direction {direction:?}")))
        }
    } else if direction == "left" {
        Ok(idx - 1)
    } else {
        Err(value_error(format!("unknown direction {direction:?}")))
    }
}

/// Bidirectional ring all-gather host reference matching `ag_kernel`'s split-half strategy.
pub fn all_gather_ring(shards: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, CoreIrError> {
    let n = shards.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let shard_len = shards[0].len();
    if shards.iter().any(|shard| shard.len() != shard_len) {
        return Err(assertion_error("all shards must have the same shape"));
    }
    let half = shard_len / 2;
    let gathered_len = n
        .checked_mul(shard_len)
        .ok_or_else(|| overflow_error("all-gather output shape exceeds host limits"))?;
    let mut out = vec![vec![0.0; gathered_len]; n];
    // Initial local copy
    for (d, s) in shards.iter().enumerate() {
        let start = d
            .checked_mul(shard_len)
            .ok_or_else(|| overflow_error("all-gather shard offset exceeds host limits"))?;
        let end = start
            .checked_add(shard_len)
            .ok_or_else(|| overflow_error("all-gather shard offset exceeds host limits"))?;
        out[d][start..end].copy_from_slice(s);
    }
    // Bidirectional ring propagation
    for i in 0..n.saturating_sub(1) {
        let prev = out.clone();
        for my_id in 0..n {
            let right_nbr = get_neighbor(my_id, n, "right")?;
            let right_slot = my_id
                .checked_add(n - i)
                .ok_or_else(|| overflow_error("all-gather ring index exceeds host limits"))?
                % n;
            let r_base = right_slot
                .checked_mul(shard_len)
                .and_then(|base| base.checked_add(half))
                .ok_or_else(|| overflow_error("all-gather slice offset exceeds host limits"))?;
            let r_end = r_base
                .checked_add(shard_len - half)
                .ok_or_else(|| overflow_error("all-gather slice offset exceeds host limits"))?;
            out[right_nbr][r_base..r_end].copy_from_slice(&prev[my_id][r_base..r_end]);

            let left_nbr = get_neighbor(my_id, n, "left")?;
            let left_slot = my_id
                .checked_add(i)
                .ok_or_else(|| overflow_error("all-gather ring index exceeds host limits"))?
                % n;
            let l_base = left_slot
                .checked_mul(shard_len)
                .ok_or_else(|| overflow_error("all-gather slice offset exceeds host limits"))?;
            let l_end = l_base
                .checked_add(half)
                .ok_or_else(|| overflow_error("all-gather slice offset exceeds host limits"))?;
            out[left_nbr][l_base..l_end].copy_from_slice(&prev[my_id][l_base..l_end]);
        }
    }
    Ok(out)
}
