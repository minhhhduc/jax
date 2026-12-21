//! Source translation of `jax/experimental/pallas/ops/tpu/megablox/gmm.py`
//! (grouped matrix multiplication backed by `faer` via `linalg_adapter::matmul`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::linalg_adapter;

pub const KERNEL_NAME: &str = "gmm";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupMetadata {
    pub group_offsets: Vec<usize>,
    pub group_ids: Vec<usize>,
    pub m_tile_ids: Vec<usize>,
}

pub fn calculate_num_tiles(x: usize, tile: usize) -> Result<usize, CoreIrError> {
    if tile == 0 {
        return Err(value_error("tile size must be positive"));
    }
    if x % tile != 0 {
        return Err(value_error(format!(
            "{x} must be divisible by x-dimension tile size ({tile})."
        )));
    }
    Ok(x / tile)
}

pub fn calculate_irregular_num_tiles(x: usize, tile: usize) -> Result<(usize, usize), CoreIrError> {
    if tile == 0 {
        return Err(value_error("tile size must be positive"));
    }
    Ok((x / tile + usize::from(x % tile != 0), x % tile))
}

/// Build the group/tile metadata consumed by the TPU GMM front-end.
pub fn make_group_metadata(
    group_sizes: &[usize],
    m: usize,
    tm: usize,
    start_group: usize,
    num_nonzero_groups: usize,
    visit_empty_groups: bool,
) -> Result<(GroupMetadata, usize), CoreIrError> {
    if group_sizes.is_empty() {
        return Err(value_error("group_sizes must not be empty"));
    }
    if tm == 0 {
        return Err(value_error("tile size must be positive"));
    }
    if num_nonzero_groups == 0
        || start_group >= group_sizes.len()
        || num_nonzero_groups > group_sizes.len() - start_group
    {
        return Err(value_error("group range is outside group_sizes"));
    }
    let total_rows = group_sizes.iter().try_fold(0usize, |total, &size| {
        total.checked_add(size).ok_or_else(|| value_error("group sizes overflow usize"))
    })?;
    if total_rows != m {
        return Err(value_error(format!(
            "group sizes sum to {total_rows}, expected m={m}"
        )));
    }

    let mut group_offsets = Vec::with_capacity(group_sizes.len() + 1);
    group_offsets.push(0usize);
    for &size in group_sizes {
        let next = group_offsets
            .last()
            .copied()
            .unwrap()
            .checked_add(size)
            .ok_or_else(|| value_error("group offset overflows usize"))?;
        group_offsets.push(next);
    }
    let tiles_m = calculate_num_tiles(m, tm)?;
    let total_repeat_length = tiles_m
        .checked_add(group_sizes.len())
        .and_then(|length| length.checked_sub(1))
        .ok_or_else(|| value_error("GMM metadata length overflows usize"))?;

    let mut rounded_group_tiles = Vec::with_capacity(group_sizes.len());
    for (i, &size) in group_sizes.iter().enumerate() {
        let start = group_offsets[i] / tm * tm;
        let end = group_offsets[i + 1]
            .checked_add(tm - 1)
            .ok_or_else(|| value_error("rounded group offset overflows usize"))?
            / tm
            * tm;
        let rounded = if size == 0 { 0 } else { end - start };
        rounded_group_tiles.push(rounded / tm);
    }
    if visit_empty_groups {
        for (tiles, &size) in rounded_group_tiles.iter_mut().zip(group_sizes) {
            if size == 0 {
                *tiles = 1;
            }
        }
    }

    let mut group_ids = Vec::with_capacity(total_repeat_length);
    for (group_id, &tiles) in rounded_group_tiles.iter().enumerate() {
        group_ids.extend(std::iter::repeat_n(group_id, tiles));
    }
    if group_ids.len() > total_repeat_length {
        return Err(value_error("group metadata has too many tile visits"));
    }
    let pad_group = *group_ids.last().unwrap_or(&0);
    group_ids.resize(total_repeat_length, pad_group);

    let mut tile_visits = vec![1usize; tiles_m];
    for (group_id, &size) in group_sizes.iter().enumerate() {
        let aligned = group_offsets[group_id] % tm == 0;
        let mut partial = aligned || size == 0;
        if visit_empty_groups && size == 0 {
            partial = false;
        }
        if !partial {
            let tile_id = group_offsets[group_id] / tm;
            if tile_id < tiles_m {
                tile_visits[tile_id] = tile_visits[tile_id]
                    .checked_add(1)
                    .ok_or_else(|| value_error("tile visit count overflows usize"))?;
            }
        }
    }
    let mut m_tile_ids = Vec::with_capacity(total_repeat_length);
    for (tile_id, &visits) in tile_visits.iter().enumerate() {
        m_tile_ids.extend(std::iter::repeat_n(tile_id, visits));
    }
    if m_tile_ids.len() > total_repeat_length {
        return Err(value_error("GMM metadata has too many m-tile visits"));
    }
    m_tile_ids.resize(total_repeat_length, tiles_m.saturating_sub(1));

    let first_tile_in_shard = group_ids
        .iter()
        .take_while(|&&group_id| group_id < start_group)
        .count();
    group_ids.rotate_left(first_tile_in_shard);
    m_tile_ids.rotate_left(first_tile_in_shard);

    let end_group = start_group + num_nonzero_groups;
    let num_tiles = rounded_group_tiles[start_group..end_group]
        .iter()
        .try_fold(0usize, |total, &tiles| {
            total
                .checked_add(tiles)
                .ok_or_else(|| value_error("active GMM tile count overflows usize"))
        })?;
    Ok((
        GroupMetadata {
            group_offsets,
            group_ids,
            m_tile_ids,
        },
        num_tiles,
    ))
}

pub fn group_size(metadata: &GroupMetadata, grid_id: usize) -> Result<usize, CoreIrError> {
    let group_id = *metadata
        .group_ids
        .get(grid_id)
        .ok_or_else(|| value_error("GMM grid id is out of range"))?;
    let start = metadata.group_offsets[group_id];
    let end = metadata.group_offsets[group_id + 1];
    Ok(end - start)
}

pub fn store_mask(
    metadata: &GroupMetadata,
    grid_id: usize,
    tm: usize,
    tn: usize,
) -> Result<Vec<Vec<bool>>, CoreIrError> {
    if tm == 0 || tn == 0 {
        return Err(value_error("store mask dimensions must be positive"));
    }
    let group_id = *metadata
        .group_ids
        .get(grid_id)
        .ok_or_else(|| value_error("GMM grid id is out of range"))?;
    let start = metadata.group_offsets[group_id];
    let end = metadata.group_offsets[group_id + 1];
    let m_id = metadata
        .m_tile_ids
        .get(grid_id)
        .copied()
        .ok_or_else(|| value_error("GMM grid id is out of range"))?
        .checked_mul(tm)
        .ok_or_else(|| value_error("GMM store mask offset overflows usize"))?;
    Ok((0..tm)
        .map(|row| {
            let valid = m_id + row >= start && m_id + row < end;
            vec![valid; tn]
        })
        .collect())
}

/// Grouped matrix multiplication: multiplies consecutive row groups of `lhs` (`m x k`)
/// by corresponding group matrices in `rhs` (`num_groups x k x n`).
pub fn gmm_f64(
    lhs: &[f64],
    k: usize,
    rhs: &[f64],
    n: usize,
    group_sizes: &[usize],
) -> Vec<f64> {
    let total_m: usize = group_sizes.iter().sum();
    let mut out = Vec::with_capacity(total_m * n);
    let mut row_offset = 0_usize;
    for (g, &gm) in group_sizes.iter().enumerate() {
        if gm == 0 {
            continue;
        }
        let lhs_slice = &lhs[row_offset * k..(row_offset + gm) * k];
        let rhs_slice = &rhs[g * k * n..(g + 1) * k * n];
        out.extend(linalg_adapter::matmul(lhs_slice, gm, k, rhs_slice, n));
        row_offset += gm;
    }
    out
}
