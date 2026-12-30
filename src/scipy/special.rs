//! Public `jax.scipy.special` facade (upstream `jax/scipy/special/__init__.py`).

pub use crate::_src::scipy::special::{
    SCIPY_SPECIAL_PUBLIC_EXPORTS, bessel_i0e, bessel_i1e, beta, betainc, betaln, comb, digamma,
    entr, erf, erfc, erfinv, expit, factorial, gamma, gammainc, gammaincc, gammaln,
    has_special_export, huber_f64, kl_div_f64, log_ndtr, logit, native_boundary, ndtr, ndtri,
    pseudo_huber_f64, xlog1py, xlog1py_f64, xlogy, xlogy_f64,
};
