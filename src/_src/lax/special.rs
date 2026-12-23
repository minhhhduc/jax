//! Port of `jax/_src/lax/special.py` (special functions over `f64`).

pub use crate::_src::lax::bessel::{bessel_i0, bessel_i0e, bessel_i1, bessel_i1e};
pub use crate::_src::lax::digamma::digamma;
pub use crate::_src::lax::erf::{erf, erf_inv, erfc};
pub use crate::_src::lax::lgamma::lgamma;

/// Regularized incomplete beta function `I_x(a, b)`.
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    so_special::betainc(a, b, x)
}

/// Regularized lower incomplete gamma function `P(a, x)`.
pub fn igamma(a: f64, x: f64) -> f64 {
    so_special::gammainc(a, x)
}

/// Regularized upper incomplete gamma function `Q(a, x)`.
pub fn igammac(a: f64, x: f64) -> f64 {
    so_special::gammaincc(a, x)
}
