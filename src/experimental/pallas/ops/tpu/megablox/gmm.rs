//! Source translation of `jax/experimental/pallas/ops/tpu/megablox/gmm.py`
//! (grouped matrix multiplication backed by `faer` via `linalg_adapter::matmul`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::linalg_adapter;

use super::common;

pub const KERNEL_NAME: &str = "gmm";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn python_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_string(),
        [one] => format!("({one},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Contract shared by the source `gmm` and `tgmm` entry points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GmmContract {
    pub lhs_shape: Vec<usize>,
    pub rhs_shape: Vec<usize>,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub num_groups: usize,
    pub num_current_groups: usize,
    pub input_dtype: DType,
    pub preferred_element_type: DType,
    pub tiling: (usize, usize, usize),
    pub group_offset: usize,
    pub transpose_rhs: bool,
}

/// Source `_validate_args`, kept independent of array storage and kernels.
pub fn validate_args(
    lhs_ndim: usize,
    lhs_dtype: DType,
    rhs_ndim: usize,
    rhs_dtype: DType,
    group_sizes_dtype: DType,
    expected_rhs_dims: usize,
    device_kind: &str,
) -> Result<DType, CoreIrError> {
    if lhs_ndim != 2 {
        return Err(value_error(format!(
            "Expected 2-tensor for 'lhs' but got {lhs_ndim}-tensor."
        )));
    }
    common::assert_is_supported_dtype(lhs_dtype)?;
    if rhs_ndim != expected_rhs_dims {
        return Err(value_error(format!(
            "Expected {expected_rhs_dims}-tensor for 'rhs' but got {rhs_ndim}-tensor."
        )));
    }
    common::assert_is_supported_dtype(rhs_dtype)?;
    if group_sizes_dtype != DType::Int32 {
        return Err(value_error(format!(
            "Expected 32-bit integer 'group_sizes' but got {group_sizes_dtype}."
        )));
    }
    Ok(common::select_input_dtype(
        lhs_dtype,
        rhs_dtype,
        common::supports_bfloat16_matmul_for_device(device_kind),
    ))
}

/// Normalize the scalar `group_offset` accepted by source `gmm`.
pub fn normalize_group_offset(shape: &[usize], value: usize) -> Result<usize, CoreIrError> {
    if !shape.is_empty() {
        return Err(value_error(format!(
            "group_offset must be a ()-shaped array. Got: {}.",
            python_shape(shape)
        )));
    }
    Ok(value)
}

/// Resolve a fixed tile tuple, or reproduce the source no-tuned-tiling error.
pub fn resolve_tiling(
    tiling: Option<(usize, usize, usize)>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(usize, usize, usize), CoreIrError> {
    let tiling = tiling.ok_or_else(|| {
        value_error(format!(
            "No tuned tiling found for (m, k, n) = ({m}, {k}, {n})"
        ))
    })?;
    calculate_irregular_num_tiles(k, tiling.1)?;
    calculate_irregular_num_tiles(n, tiling.2)?;
    if tiling.0 == 0 {
        return Err(value_error("tile size must be positive"));
    }
    Ok(tiling)
}

fn validate_existing_output(
    preferred_element_type: DType,
    existing_out_dtype: Option<DType>,
) -> Result<(), CoreIrError> {
    if let Some(existing) = existing_out_dtype {
        if existing != preferred_element_type {
            return Err(value_error(
                "Existing output dtype must match preferred_element_type.",
            ));
        }
    }
    Ok(())
}

/// Validate the frontend contract for source `gmm`; no Pallas kernel is run.
pub fn validate_gmm_contract(
    lhs_shape: &[usize],
    lhs_dtype: DType,
    rhs_shape: &[usize],
    rhs_dtype: DType,
    group_sizes_dtype: DType,
    preferred_element_type: DType,
    tiling: Option<(usize, usize, usize)>,
    group_offset_shape: &[usize],
    group_offset: usize,
    existing_out_dtype: Option<DType>,
    transpose_rhs: bool,
    device_kind: &str,
) -> Result<GmmContract, CoreIrError> {
    let input_dtype = validate_args(
        lhs_shape.len(),
        lhs_dtype,
        rhs_shape.len(),
        rhs_dtype,
        group_sizes_dtype,
        3,
        device_kind,
    )?;
    let tiling = resolve_tiling(
        tiling,
        *lhs_shape.first().unwrap_or(&0),
        *lhs_shape.get(1).unwrap_or(&0),
        if transpose_rhs {
            *rhs_shape.get(1).unwrap_or(&0)
        } else {
            *rhs_shape.get(2).unwrap_or(&0)
        },
    )?;
    let group_offset = normalize_group_offset(group_offset_shape, group_offset)?;
    validate_existing_output(preferred_element_type, existing_out_dtype)?;
    Ok(GmmContract {
        lhs_shape: lhs_shape.to_vec(),
        rhs_shape: rhs_shape.to_vec(),
        m: lhs_shape[0],
        k: lhs_shape[1],
        n: if transpose_rhs { rhs_shape[1] } else { rhs_shape[2] },
        num_groups: rhs_shape[0],
        num_current_groups: rhs_shape[0],
        input_dtype,
        preferred_element_type,
        tiling,
        group_offset,
        transpose_rhs,
    })
}

/// Validate the frontend contract for source `tgmm`; no Pallas kernel is run.
pub fn validate_tgmm_contract(
    lhs_shape: &[usize],
    lhs_dtype: DType,
    rhs_shape: &[usize],
    rhs_dtype: DType,
    group_sizes_len: usize,
    group_sizes_dtype: DType,
    preferred_element_type: DType,
    tiling: Option<(usize, usize, usize)>,
    group_offset_shape: &[usize],
    group_offset: usize,
    num_actual_groups: Option<usize>,
    existing_out_dtype: Option<DType>,
    device_kind: &str,
) -> Result<GmmContract, CoreIrError> {
    let input_dtype = validate_args(
        lhs_shape.len(),
        lhs_dtype,
        rhs_shape.len(),
        rhs_dtype,
        group_sizes_dtype,
        2,
        device_kind,
    )?;
    let tiling = resolve_tiling(tiling, lhs_shape[1], lhs_shape[0], rhs_shape[1])?;
    let group_offset = normalize_group_offset(group_offset_shape, group_offset)?;
    validate_existing_output(preferred_element_type, existing_out_dtype)?;
    Ok(GmmContract {
        lhs_shape: lhs_shape.to_vec(),
        rhs_shape: rhs_shape.to_vec(),
        m: lhs_shape[1],
        k: lhs_shape[0],
        n: rhs_shape[1],
        num_groups: group_sizes_len,
        num_current_groups: num_actual_groups.unwrap_or(group_sizes_len),
        input_dtype,
        preferred_element_type,
        tiling,
        group_offset,
        transpose_rhs: false,
    })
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

/// Source `_zero_uninitialized_memory` row mask for an output descriptor.
pub fn zero_uninitialized_mask(
    group_offsets: &[usize],
    start_group: usize,
    num_nonzero_groups: usize,
    out_rows: usize,
) -> Result<Vec<bool>, CoreIrError> {
    let end_group = start_group
        .checked_add(num_nonzero_groups)
        .ok_or_else(|| value_error("GMM group range overflows usize"))?;
    let start = *group_offsets
        .get(start_group)
        .ok_or_else(|| value_error("GMM start group is out of range"))?;
    let end = *group_offsets
        .get(end_group)
        .ok_or_else(|| value_error("GMM end group is out of range"))?;
    Ok((0..out_rows).map(|row| row >= start && row < end).collect())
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
