//! Port of `jax/scipy/interpolate.py` (1-D linear grid interpolation).

use crate::_src::core::CoreIrError;

pub const INTERPOLATE_PUBLIC_EXPORTS: &[&str] = &["RegularGridInterpolator"];

pub fn has_interpolate_export(name: &str) -> bool {
    INTERPOLATE_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

/// Evaluates 1-D piecewise linear interpolation on strictly increasing `xp` / `fp`.
pub fn interp_linear(x: f64, xp: &[f64], fp: &[f64]) -> Result<f64, &'static str> {
    if xp.is_empty() || xp.len() != fp.len() {
        return Err("xp and fp must be non-empty and equal length");
    }
    if x <= xp[0] {
        return Ok(fp[0]);
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return Ok(fp[last]);
    }
    let idx = xp.partition_point(|&v| v < x);
    let x0 = xp[idx - 1];
    let x1 = xp[idx];
    let t = (x - x0) / (x1 - x0);
    Ok(fp[idx - 1] * (1.0 - t) + fp[idx] * t)
}

/// Evaluates 2-D bilinear interpolation on a row-major `fp` grid of shape `[xp.len(), yp.len()]`.
pub fn interp_2d_bilinear(
    x: f64,
    y: f64,
    xp: &[f64],
    yp: &[f64],
    fp: &[f64],
) -> Result<f64, &'static str> {
    if xp.is_empty() || yp.is_empty() || fp.len() != xp.len() * yp.len() {
        return Err("invalid 2-D grid dimensions");
    }
    let nx = xp.len();
    let ny = yp.len();
    let (ix0, ix1, tx) = if x <= xp[0] {
        (0, 0, 0.0)
    } else if x >= xp[nx - 1] {
        (nx - 1, nx - 1, 0.0)
    } else {
        let i1 = xp.partition_point(|&v| v < x);
        let i0 = i1 - 1;
        (i0, i1, (x - xp[i0]) / (xp[i1] - xp[i0]))
    };
    let (iy0, iy1, ty) = if y <= yp[0] {
        (0, 0, 0.0)
    } else if y >= yp[ny - 1] {
        (ny - 1, ny - 1, 0.0)
    } else {
        let j1 = yp.partition_point(|&v| v < y);
        let j0 = j1 - 1;
        (j0, j1, (y - yp[j0]) / (yp[j1] - yp[j0]))
    };
    let f00 = fp[ix0 * ny + iy0];
    let f01 = fp[ix0 * ny + iy1];
    let f10 = fp[ix1 * ny + iy0];
    let f11 = fp[ix1 * ny + iy1];
    let c0 = f00 * (1.0 - ty) + f01 * ty;
    let c1 = f10 * (1.0 - ty) + f11 * ty;
    Ok(c0 * (1.0 - tx) + c1 * tx)
}
