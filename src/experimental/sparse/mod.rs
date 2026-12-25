//! Port of `jax/experimental/sparse` (`BCOO` batched coordinate sparse array).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn dense_len(shape: [usize; 2]) -> Result<usize, CoreIrError> {
    shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| overflow_error("sparse matrix shape exceeds usize"))
}

/// 2-D COO sparse matrix mirroring `jax.experimental.sparse.BCOO`.
#[derive(Clone, Debug, PartialEq)]
pub struct BCOO {
    pub data: Vec<f64>,
    pub indices: Vec<[usize; 2]>,
    pub shape: [usize; 2],
}

impl BCOO {
    /// Construct a validated 2-D [`BCOO`] matrix.
    pub fn new(
        data: Vec<f64>,
        indices: Vec<[usize; 2]>,
        shape: [usize; 2],
    ) -> Result<Self, CoreIrError> {
        dense_len(shape)?;
        if data.len() != indices.len() {
            return Err(value_error(format!(
                "Invalid data.shape=({},) for nse={}, n_batch=0, n_dense=0",
                data.len(),
                indices.len()
            )));
        }
        Ok(Self {
            data,
            indices,
            shape,
        })
    }

    /// Build a [`BCOO`] matrix from a dense row-major 2-D buffer.
    pub fn fromdense(dense: &[f64], shape: [usize; 2]) -> Result<Self, CoreIrError> {
        if dense.len() != dense_len(shape)? {
            return Err(value_error("dense buffer length does not match shape"));
        }
        let mut data = Vec::new();
        let mut indices = Vec::new();
        for r in 0..shape[0] {
            for c in 0..shape[1] {
                let v = dense[r * shape[1] + c];
                if v != 0.0 {
                    data.push(v);
                    indices.push([r, c]);
                }
            }
        }
        Ok(Self {
            data,
            indices,
            shape,
        })
    }

    /// Number of stored entries (source `nse`).
    pub fn nse(&self) -> usize {
        self.data.len()
    }

    /// Materialize this sparse matrix into a row-major dense buffer.
    pub fn todense(&self) -> Result<Vec<f64>, CoreIrError> {
        Ok(self.as_csr()?.to_dense().iter().copied().collect())
    }

    /// Sparse matrix-vector product `A @ x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, CoreIrError> {
        if x.len() != self.shape[1] {
            return Err(value_error(format!(
                "matvec vector length {} does not match matrix cols {}",
                x.len(),
                self.shape[1]
            )));
        }
        let mat = self.as_csr()?;
        let rhs = ndarray::ArrayView1::from(x);
        Ok((&mat * &rhs).to_vec())
    }

    fn as_csr(&self) -> Result<sprs::CsMat<f64>, CoreIrError> {
        dense_len(self.shape)?;
        if self.data.len() != self.indices.len() {
            return Err(value_error(format!(
                "Invalid data.shape=({},) for nse={}, n_batch=0, n_dense=0",
                self.data.len(),
                self.indices.len()
            )));
        }
        let mut matrix = sprs::TriMat::with_capacity(self.shape.into(), self.data.len());
        for (&value, &[row, col]) in self.data.iter().zip(self.indices.iter()) {
            if row < self.shape[0] && col < self.shape[1] {
                matrix.add_triplet(row, col, value);
            }
        }
        Ok(matrix.to_csr())
    }
}

/// 2-D CSR (Compressed Sparse Row) matrix mirroring `jax.experimental.sparse.CSR`.
#[derive(Clone, Debug, PartialEq)]
pub struct CSR {
    pub data: Vec<f64>,
    pub indices: Vec<usize>,
    pub indptr: Vec<usize>,
    pub shape: [usize; 2],
}

impl CSR {
    /// Construct a CSR matrix after validating its row-pointer and index bounds.
    /// Duplicate and unsorted column indices within a row are accepted and
    /// summed/sorted on conversion via `sprs::TriMat::to_csr()`.
    pub fn new(
        data: Vec<f64>,
        indices: Vec<usize>,
        indptr: Vec<usize>,
        shape: [usize; 2],
    ) -> Result<Self, CoreIrError> {
        dense_len(shape)?;
        let expected_indptr = shape[0]
            .checked_add(1)
            .ok_or_else(|| overflow_error("CSR row pointer shape exceeds usize"))?;
        if indptr.len() != expected_indptr {
            return Err(value_error(format!(
                "invalid CSR structure: indptr length {} does not match {}",
                indptr.len(),
                expected_indptr
            )));
        }
        if data.len() != indices.len() || indptr.first() != Some(&0) || indptr.last() != Some(&data.len()) {
            return Err(value_error("invalid CSR structure: inconsistent data/indices/indptr lengths"));
        }
        if indptr.windows(2).any(|w| w[0] > w[1]) || indices.iter().any(|&c| c >= shape[1]) {
            return Err(value_error("invalid CSR structure: out-of-bounds indices or non-monotonic indptr"));
        }
        Ok(Self {
            data,
            indices,
            indptr,
            shape,
        })
    }

    /// Build a [`CSR`] matrix from a dense row-major 2-D buffer.
    pub fn fromdense(dense: &[f64], shape: [usize; 2]) -> Result<Self, CoreIrError> {
        if dense.len() != dense_len(shape)? {
            return Err(value_error("dense buffer length does not match shape"));
        }
        let mut data = Vec::new();
        let mut indices = Vec::new();
        let indptr_capacity = shape[0]
            .checked_add(1)
            .ok_or_else(|| overflow_error("CSR row pointer shape exceeds usize"))?;
        let mut indptr = Vec::with_capacity(indptr_capacity);
        indptr.push(0);
        for r in 0..shape[0] {
            for c in 0..shape[1] {
                let v = dense[r * shape[1] + c];
                if v != 0.0 {
                    data.push(v);
                    indices.push(c);
                }
            }
            indptr.push(data.len());
        }
        Self::new(data, indices, indptr, shape)
    }

    /// Number of stored entries.
    pub fn nse(&self) -> usize {
        self.data.len()
    }

    /// Materialize this CSR matrix into a row-major dense buffer.
    pub fn todense(&self) -> Result<Vec<f64>, CoreIrError> {
        Ok(self.as_csr()?.to_dense().iter().copied().collect())
    }

    /// Sparse matrix-vector product `A * x` backed by `sprs::CsMat`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, CoreIrError> {
        if x.len() != self.shape[1] {
            return Err(value_error("vector length does not match matrix columns"));
        }
        let mat = self.as_csr()?;
        let rhs = ndarray::ArrayView1::from(x);
        Ok((&mat * &rhs).to_vec())
    }

    fn as_csr(&self) -> Result<sprs::CsMat<f64>, CoreIrError> {
        dense_len(self.shape)?;
        let mut matrix = sprs::TriMat::with_capacity(self.shape.into(), self.data.len());
        for (row, window) in self.indptr.windows(2).enumerate() {
            for pos in window[0]..window[1] {
                matrix.add_triplet(row, self.indices[pos], self.data[pos]);
            }
        }
        Ok(matrix.to_csr())
    }

    /// Transpose this CSR matrix, returning a new `[cols, rows]` [`CSR`] matrix
    /// backed by `sprs::CsMat::transpose_into`.
    pub fn transpose(&self) -> Result<Self, CoreIrError> {
        let mat = self.as_csr()?;
        let t = mat.transpose_into().to_csr();
        Ok(Self {
            data: t.data().to_vec(),
            indices: t.indices().to_vec(),
            indptr: t.indptr().to_proper().to_vec(),
            shape: [t.rows(), t.cols()],
        })
    }

    /// Sparse-dense matrix product `A * B` where `B` is row-major `[cols, n]`,
    /// backed by `sprs::CsMat`.
    pub fn matmul_dense(&self, b: &[f64], b_cols: usize) -> Result<Vec<f64>, CoreIrError> {
        let expected = self
            .shape[1]
            .checked_mul(b_cols)
            .ok_or_else(|| overflow_error("dense RHS shape exceeds usize"))?;
        if b.len() != expected {
            return Err(value_error("dense RHS buffer length does not match shape"));
        }
        let mat = self.as_csr()?;
        let rhs = ndarray::ArrayView2::from_shape((self.shape[1], b_cols), b)
            .map_err(|_| value_error("invalid dense RHS shape"))?;
        Ok((&mat * &rhs).iter().copied().collect())
    }
}

pub mod _base;
pub mod _lowerings;
pub mod ad;
pub mod api;
pub mod bcoo;
pub mod bcsr;
pub mod coo;
pub mod csr;
pub mod linalg;
pub mod random;
pub mod test_util;
pub mod transform;
pub mod util;
