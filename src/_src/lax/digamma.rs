//! Port of `jax/_src/lax/digamma.py` (digamma / psi function over `f64`).

/// Logarithmic derivative of the gamma function `psi(x)`.
pub fn digamma(x: f64) -> f64 {
    so_special::digamma(x)
}
