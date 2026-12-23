//! Port of `jax/_src/lax/bessel.py` (modified Bessel functions over `f64`).

/// Exponentially scaled modified Bessel function `I0e(x)`.
pub fn bessel_i0e(x: f64) -> f64 {
    so_special::bessel_i0e(x)
}

/// Exponentially scaled modified Bessel function `I1e(x)`.
pub fn bessel_i1e(x: f64) -> f64 {
    so_special::bessel_i1e(x)
}

/// Modified Bessel function of the first kind `I0(x)`.
pub fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    so_special::bessel_i0e(ax) * ax.exp()
}

/// Modified Bessel function of the first kind `I1(x)`.
pub fn bessel_i1(x: f64) -> f64 {
    let ax = x.abs();
    let v = so_special::bessel_i1e(ax) * ax.exp();
    if x < 0.0 { -v } else { v }
}
