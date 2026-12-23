//! Port of `jax/_src/lax/erf.py` (error functions over `f64`).

/// Gauss error function `erf(x)`.
pub fn erf(x: f64) -> f64 {
    so_special::erf(x)
}

/// Complementary error function `erfc(x)`.
pub fn erfc(x: f64) -> f64 {
    so_special::erfc(x)
}

/// Inverse error function `erf_inv(x)`.
pub fn erf_inv(x: f64) -> f64 {
    so_special::erfinv(x)
}
