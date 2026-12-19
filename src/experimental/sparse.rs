//! Port of `jax/experimental/sparse` (`BCOO` batched coordinate sparse array).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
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
        if data.len() != indices.len() {
            return Err(value_error(format!(
                "BCOO data length {} does not match indices length {}",
                data.len(),
                indices.len()
            )));
        }
        for &[r, c] in &indices {
            if r >= shape[0] || c >= shape[1] {
                return Err(value_error(format!(
                    "BCOO index [{r}, {c}] out of bounds for shape {shape:?}"
                )));
            }
        }
        Ok(Self {
            data,
            indices,
            shape,
        })
    }

    /// Build a [`BCOO`] matrix from a dense row-major 2-D buffer.
    pub fn fromdense(dense: &[f64], shape: [usize; 2]) -> Result<Self, CoreIrError> {
        if dense.len() != shape[0] * shape[1] {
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
    pub fn todense(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.shape[0] * self.shape[1]];
        for (&val, &[r, c]) in self.data.iter().zip(self.indices.iter()) {
            out[r * self.shape[1] + c] += val;
        }
        out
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
        let mut out = vec![0.0; self.shape[0]];
        for (&val, &[r, c]) in self.data.iter().zip(self.indices.iter()) {
            out[r] += val * x[c];
        }
        Ok(out)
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
    /// Build a [`CSR`] matrix from a dense row-major 2-D buffer.
    pub fn fromdense(dense: &[f64], shape: [usize; 2]) -> Result<Self, CoreIrError> {
        if dense.len() != shape[0] * shape[1] {
            return Err(value_error("dense buffer length does not match shape"));
        }
        let mut data = Vec::new();
        let mut indices = Vec::new();
        let mut indptr = Vec::with_capacity(shape[0] + 1);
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
        Ok(Self {
            data,
            indices,
            indptr,
            shape,
        })
    }

    /// Number of stored entries.
    pub fn nse(&self) -> usize {
        self.data.len()
    }

    /// Materialize this CSR matrix into a row-major dense buffer.
    pub fn todense(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.shape[0] * self.shape[1]];
        for r in 0..self.shape[0] {
            for k in self.indptr[r]..self.indptr[r + 1] {
                out[r * self.shape[1] + self.indices[k]] += self.data[k];
            }
        }
        out
    }

    /// Sparse matrix-vector product `A * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, CoreIrError> {
        if x.len() != self.shape[1] {
            return Err(value_error("vector length does not match matrix columns"));
        }
        let mut out = vec![0.0; self.shape[0]];
        for (r, slot) in out.iter_mut().enumerate() {
            for k in self.indptr[r]..self.indptr[r + 1] {
                *slot += self.data[k] * x[self.indices[k]];
            }
        }
        Ok(out)
    }

    /// Transpose this CSR matrix, returning a new `[cols, rows]` [`CSR`] matrix.
    pub fn transpose(&self) -> Self {
        let [rows, cols] = self.shape;
        let mut counts = vec![0_usize; cols];
        for &c in &self.indices {
            counts[c] += 1;
        }
        let mut indptr = Vec::with_capacity(cols + 1);
        indptr.push(0);
        for &cnt in &counts {
            indptr.push(indptr.last().copied().unwrap() + cnt);
        }
        let mut next = indptr.clone();
        let mut data = vec![0.0; self.data.len()];
        let mut indices = vec![0_usize; self.indices.len()];
        for r in 0..rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[k];
                let dst = next[c];
                indices[dst] = r;
                data[dst] = self.data[k];
                next[c] += 1;
            }
        }
        Self {
            data,
            indices,
            indptr,
            shape: [cols, rows],
        }
    }

    /// Sparse-dense matrix product `A * B` where `B` is row-major `[cols, n]`.
    pub fn matmul_dense(&self, b: &[f64], b_cols: usize) -> Result<Vec<f64>, CoreIrError> {
        if b.len() != self.shape[1] * b_cols {
            return Err(value_error("dense RHS buffer length does not match shape"));
        }
        let mut out = vec![0.0; self.shape[0] * b_cols];
        for r in 0..self.shape[0] {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[k];
                let a_val = self.data[k];
                for j in 0..b_cols {
                    out[r * b_cols + j] += a_val * b[c * b_cols + j];
                }
            }
        }
        Ok(out)
    }
}
