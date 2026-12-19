//! Port of `jax/_src/earray.py` (extended-dtype array wrapper).

use crate::_src::avals::AvalDType;
use crate::_src::basearray::BaseArray;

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

    pub fn is_empty(&self) -> bool {
        self.size() == 0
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
