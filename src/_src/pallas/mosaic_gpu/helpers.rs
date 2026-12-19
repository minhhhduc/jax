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
