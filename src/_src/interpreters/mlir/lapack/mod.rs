//! CPU LAPACK custom-call lowering for jax/_src/interpreters/mlir.py.
//!
//! Cohesive Rust-owned submodules under R-26 so the upstream-shaped mlir.rs
//! facade stays stable while LAPACK custom calls stay isolated.

mod factorization;
mod spectral;

pub(super) use self::factorization::{
    lower_cholesky_eqn, lower_geqp3_eqn, lower_geqrf_eqn, lower_householder_product_eqn,
    lower_lu_eqn, lower_qr_eqn, lower_triangular_solve_eqn,
};
pub(super) use self::spectral::{lower_eig_eqn, lower_eigh_eqn, lower_schur_eqn, lower_svd_eqn};