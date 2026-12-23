//! Port of `jax/_src/earray.py` (extended-dtype array wrapper).

use crate::_src::avals::AvalDType;
use crate::_src::basearray::BaseArray;
use crate::_src::core::ShapedArray;
use crate::_src::dtypes::{DtypeError, itemsize_bits};
use num_bigint::BigInt;

/// Array wrapper holding an explicit extended `dtype` and shape alongside data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EArray<T> {
    pub shape: Vec<usize>,
    pub dtype: AvalDType,
    pub data: T,
}

impl<T> EArray<T> {
    pub fn new(shape: Vec<usize>, dtype: AvalDType, data: T) -> Self {
        Self { shape, dtype, data }
    }

    pub fn len(&self) -> Option<usize> {
        self.shape.first().copied()
    }

    pub fn aval(&self) -> ShapedArray {
        ShapedArray::new(
            self.shape.iter().map(|&dim| BigInt::from(dim)).collect(),
            self.dtype.dtype,
            false,
        )
    }

    pub fn data(&self) -> &T {
        &self.data
    }

    pub fn itemsize_bits(&self) -> Result<u16, DtypeError> {
        itemsize_bits(self.dtype.dtype)
    }

    pub fn itemsize(&self) -> Result<usize, DtypeError> {
        Ok(usize::from(self.itemsize_bits()?).div_ceil(8))
    }

    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }
}

impl<T: Clone> EArray<T> {
    pub fn copy(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            dtype: self.dtype,
            data: self.data.clone(),
        }
    }
}

impl<T> BaseArray for EArray<T> {
    fn dtype(&self) -> AvalDType {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }
}
