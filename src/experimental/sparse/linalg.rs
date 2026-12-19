//! Port of `jax/experimental/sparse/linalg.py` (re-exporting `scipy::sparse::linalg`).
pub use crate::scipy::sparse::linalg::{bicgstab, cg, gauss_seidel_solve, gmres, jacobi_solve};
