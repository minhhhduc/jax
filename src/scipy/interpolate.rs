//! Port of `jax/scipy/interpolate.py` (1-D linear grid interpolation).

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
