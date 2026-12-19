//! Array constructors from `jax/_src/numpy/array_constructors.py`.

use crate::_src::core::CoreIrValue;
use crate::_src::host_array::HostArray;

pub fn array(values: Vec<f32>) -> CoreIrValue {
    std::sync::Arc::new(HostArray::from_vec_f32(values)) as CoreIrValue
}
