//! Public `jax.lax.linalg` facade.

use crate::_src::core::CoreIrError;

pub use crate::_src::lax::linalg::*;

/// Names exported by the pinned `jax.lax.linalg` facade.
pub const LAX_LINALG_PUBLIC_EXPORTS: &[&str] = &[
    "EigImplementation",
    "EighImplementation",
    "SvdAlgorithm",
    "cholesky",
    "cholesky_p",
    "cholesky_update",
    "cholesky_update_p",
    "eig",
    "eig_p",
    "eigh",
    "eigh_p",
    "hessenberg",
    "hessenberg_p",
    "householder_product",
    "householder_product_p",
    "lu",
    "lu_p",
    "lu_pivots_to_permutation",
    "lu_pivots_to_permutation_p",
    "ormqr",
    "ormqr_p",
    "qdwh",
    "qr",
    "qr_p",
    "schur",
    "schur_p",
    "svd",
    "svd_p",
    "symmetric_product",
    "symmetric_product_p",
    "triangular_solve",
    "triangular_solve_p",
    "tridiagonal",
    "tridiagonal_p",
    "tridiagonal_solve",
    "tridiagonal_solve_p",
];

pub fn has_linalg_export(name: &str) -> bool {
    LAX_LINALG_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
