//! Port of `jax/_src/lax/linalg.py` facade over `crate::scipy::linalg`
//! and `crate::numpy::linalg` host decompositions.

pub use crate::numpy::linalg::{det, inv, matrix_power, norm, solve};
pub use crate::scipy::linalg::{cholesky, eigh, lu, qr, solve_triangular, svd};
