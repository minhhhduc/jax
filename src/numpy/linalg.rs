//! Compatibility facade for the internal `jax/_src/numpy/linalg` module.

use crate::_src::core::CoreIrError;

pub use crate::_src::numpy::linalg::*;
pub use crate::_src::numpy::linalg::matmul_ as matmul;

pub const NUMPY_LINALG_PUBLIC_EXPORTS: &[&str] = &[
    "cholesky",
    "cond",
    "cross",
    "det",
    "diagonal",
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "inv",
    "lstsq",
    "matmul",
    "matrix_norm",
    "matrix_power",
    "matrix_rank",
    "matrix_transpose",
    "multi_dot",
    "norm",
    "outer",
    "pinv",
    "qr",
    "slogdet",
    "solve",
    "svd",
    "svdvals",
    "tensordot",
    "tensorinv",
    "tensorsolve",
    "trace",
    "vecdot",
    "vector_norm",
];

pub fn has_linalg_export(name: &str) -> bool {
    NUMPY_LINALG_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
