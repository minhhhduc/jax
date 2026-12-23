//! Port of `jax/experimental/sparse/linalg.py` (re-exporting `scipy::sparse::linalg`).
use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source defaults for `lobpcg_standard`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LobpcgOptions {
    pub maxiter: usize,
    pub tol: Option<f64>,
}

impl Default for LobpcgOptions {
    fn default() -> Self {
        Self {
            maxiter: 100,
            tol: None,
        }
    }
}

/// Validate the matrix/search-space contract before a native eigensolver call.
pub fn validate_lobpcg_inputs(
    matrix_shape: &[usize],
    search_shape: &[usize],
    matrix_dtype: DType,
    search_dtype: DType,
) -> Result<(), CoreIrError> {
    if search_shape.len() != 2 {
        return Err(value_error(format!(
            "X must be a rank-2 matrix, got shape {search_shape:?}"
        )));
    }
    let n = search_shape[0];
    let k = search_shape[1];
    if k == 0 {
        return Err(value_error(format!("must have search dim > 0, got {k}")));
    }
    if k.checked_mul(5).is_none_or(|value| value >= n) {
        return Err(value_error(format!(
            "expected search dim * 5 < matrix dim (got {}, {n})",
            k.saturating_mul(5)
        )));
    }
    if matrix_dtype != search_dtype {
        return Err(value_error(format!(
            "A, X must have same dtypes (were {}, {})",
            matrix_dtype.name(),
            search_dtype.name()
        )));
    }
    if matrix_shape != [n, n] {
        return Err(value_error(format!(
            "A must be ({n}, {n}) matrix A, got output {matrix_shape:?}"
        )));
    }
    Ok(())
}

pub use crate::scipy::sparse::linalg::{bicgstab, cg, gauss_seidel_solve, gmres, jacobi_solve};
