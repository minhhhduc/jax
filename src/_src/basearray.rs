//! Port of `jax/_src/basearray.py` (core array interface metadata).

use crate::_src::array::Array;
use crate::_src::avals::AvalDType;

/// Re-export of the concrete `Array` type used for type annotations.
pub type BaseArrayImpl = Array;

/// Minimal common interface shared by JAX array and extended-array types.
pub trait BaseArray {
    fn dtype(&self) -> AvalDType;
    fn shape(&self) -> &[usize];

    fn ndim(&self) -> usize {
        self.shape().len()
    }

    fn size(&self) -> usize {
        self.shape().iter().product()
    }
}

impl BaseArray for Array {
    fn dtype(&self) -> AvalDType {
        AvalDType::new(self.dtype())
    }

    fn shape(&self) -> &[usize] {
        self.shape()
    }
}
