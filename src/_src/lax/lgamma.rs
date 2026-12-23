//! Port of `jax/_src/lax/lgamma.py` (log-gamma over `f64`).

/// Natural logarithm of the absolute value of the gamma function.
pub fn lgamma(x: f64) -> f64 {
    so_special::lgamma(x)
}
