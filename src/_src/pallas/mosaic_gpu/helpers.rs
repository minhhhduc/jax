//! Source translation of `jax/_src/pallas/mosaic_gpu/helpers.py`
//! (`NDLoopInfo` and `nd_loop_schedule` interleaved partitioning + tiling).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NDLoopInfo {
    pub index: Vec<usize>,
    pub local_index: usize,
    pub num_local_steps: Option<usize>,
}

/// Computes the exact iteration indices visited by `axis_index` across `axis_size`
/// for `nd_loop(grid, collective_axes=..., tiling=...)`.
pub fn nd_loop_schedule(
    grid: &[usize],
    tiling: Option<&[usize]>,
    axis_index: usize,
    axis_size: usize,
) -> Result<Vec<NDLoopInfo>, CoreIrError> {
    let eff_grid: Vec<usize> = if let Some(t) = tiling {
        if grid.len() != t.len() {
            return Err(value_error(format!(
                "tiling={t:?} and grid={grid:?} must have same length."
            )));
        }
        let mut tile_grid = Vec::with_capacity(grid.len());
        for (&dim, &tile) in grid.iter().zip(t.iter()) {
            if tile == 0 || !dim.is_multiple_of(tile) {
                return Err(value_error(format!(
                    "Tiling {t:?} does not divide grid {grid:?}."
                )));
            }
            tile_grid.push(dim / tile);
        }
        tile_grid.extend_from_slice(t);
        tile_grid
    } else {
        grid.to_vec()
    };

    let grid_size: usize = eff_grid.iter().product();
    if axis_size == 0 || axis_index >= axis_size {
        return Err(value_error(format!(
            "axis_index ({axis_index}) must be < axis_size ({axis_size})"
        )));
    }
    let num_local_steps = if axis_index < grid_size {
        (grid_size - axis_index).div_ceil(axis_size)
    } else {
        0
    };

    let mut out = Vec::with_capacity(num_local_steps);
    for local_index in 0..num_local_steps {
        let mut step = local_index * axis_size + axis_index;
        let mut idx = vec![0usize; eff_grid.len()];
        for (i, &dim) in eff_grid.iter().enumerate().rev() {
            idx[i] = step % dim;
            step /= dim;
        }
        let index = if let Some(t) = tiling {
            let half = t.len();
            (0..half)
                .map(|i| idx[i] * t[i] + idx[half + i])
                .collect()
        } else {
            idx
        };
        out.push(NDLoopInfo {
            index,
            local_index,
            num_local_steps: Some(num_local_steps),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Sparse metadata, swizzles and the snake order
// ---------------------------------------------------------------------------

use crate::_src::dtypes::DType;

/// Source `format_tcgen05_sparse_metadata` (shape form).
///
/// Validates the metadata type/shape and returns the formatted shape
/// `(M // 128, K // 64, 128, 64)` where `K = 2 * meta.shape[1]`.
pub fn format_tcgen05_sparse_metadata(
    meta_dtype: DType,
    meta_shape: &[usize],
    operand_dtype: DType,
) -> Result<Vec<usize>, CoreIrError> {
    if meta_dtype != DType::Uint2 {
        return Err(value_error(format!(
            "Expected metadata dtype to be uint2, got: {}",
            crate::_src::lax::utils::dtype_to_string(meta_dtype)
        )));
    }
    if meta_shape.len() != 3 {
        return Err(value_error(format!(
            "Expected metadata to be 3-dimensional (M, K // 4, 2), but it is {}D",
            meta_shape.len()
        )));
    }
    let (m, k, trailing) = (meta_shape[0], meta_shape[1], meta_shape[2]);
    if trailing != 2 {
        return Err(value_error(format!(
            "Expected the trailing dimension of the metadata to be 2, got: {trailing}"
        )));
    }
    let k = k * 2;
    let bitsize = crate::_src::dtypes::itemsize_bits(operand_dtype).unwrap_or(0);
    match bitsize {
        8 | 16 => {}
        _ => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!(
                    "Sparse metadata format not implemented for operand_dtype={}",
                    crate::_src::lax::utils::dtype_to_string(operand_dtype)
                ),
            )))
        }
    }
    if !m.is_multiple_of(128) || !k.is_multiple_of(64) {
        return Err(value_error(format!(
            "cannot reshape the sparse metadata of shape ({m}, {k}) into \
             ({}, {}, 128, 64)",
            m / 128,
            k / 64
        )));
    }
    Ok(vec![m / 128, k / 64, 128, 64])
}

/// Source `find_swizzle`: the largest swizzle (in bytes) dividing the minor
/// dimension.
pub fn find_swizzle(minor_dim_bits: usize, what: &str) -> Result<usize, CoreIrError> {
    for swizzle_bytes in [128usize, 64, 32, 16] {
        if minor_dim_bits % (swizzle_bytes * 8) == 0 {
            return Ok(swizzle_bytes);
        }
    }
    let what = if what.is_empty() {
        String::new()
    } else {
        format!(" for {what}")
    };
    Err(value_error(format!(
        "No valid out swizzle{what}: minor dimension has {minor_dim_bits} bits, which is not a \
         multiple of 128 (16 bytes)"
    )))
}

/// Source `planar_snake`: map a linear index into a snake-ordered 2-D index.
pub fn planar_snake(
    lin_idx: usize,
    shape: (usize, usize),
    minor_dim: usize,
    tile_width: usize,
) -> Result<(usize, usize), CoreIrError> {
    if tile_width == 0 {
        return Err(value_error("tile_width must be positive"));
    }
    let (major_size, minor_size) = if minor_dim == 0 {
        (shape.1, shape.0)
    } else {
        (shape.0, shape.1)
    };
    let tile_size = tile_width * major_size;
    let num_full_tiles = minor_size / tile_width;
    let last_tile_width = minor_size % tile_width;
    let is_full_tile = lin_idx < num_full_tiles * tile_size;
    let (tile_idx, major, minor_within_tile) = if is_full_tile {
        let tile_idx = lin_idx / tile_size;
        let within = lin_idx % tile_size;
        (tile_idx, within / tile_width, within % tile_width)
    } else {
        let within = lin_idx - num_full_tiles * tile_size;
        if last_tile_width == 0 {
            return Err(value_error("linear index is out of the snake domain"));
        }
        (
            num_full_tiles,
            within / last_tile_width,
            within % last_tile_width,
        )
    };
    let major = if tile_idx % 2 == 0 {
        major
    } else {
        major_size - 1 - major
    };
    let minor = tile_idx * tile_width + minor_within_tile;
    Ok(if minor_dim == 0 {
        (minor, major)
    } else {
        (major, minor)
    })
}

/// Source `inline_ptx`: inline PTX assembly needs the GPU lowering hooks.
pub fn inline_ptx(_asm: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "plgpu.inline_ptx needs the inline_mgpu lowering hook",
    ))
}

/// Source `warp_map`: single-warp execution needs the WarpMesh/mpmd layers.
pub fn warp_map() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "plgpu.warp_map needs the WarpMesh and mpmd layers",
    ))
}

/// Source `dynamic_scheduling_loop`: scheduling and cancellation are native GPU operations.
pub fn dynamic_scheduling_loop_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.dynamic_scheduling_loop (native GPU scheduling)",
    }
}
