//! Port of `jax/tests/lax_numpy_setops_test.py`.

use jax::_src::core::CoreIrValue;
use jax::_src::numpy::lax_numpy as np;
use jax::_src::numpy::setops::unique;
use jax::Array;
use ndarray::{ArrayD, IxDyn};

fn f64_arr(data: &[f64]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(&[data.len()]), data.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}

fn data(value: &CoreIrValue) -> Vec<f64> {
    Array::from_core(value.clone())
        .unwrap()
        .to_host::<f64>()
        .unwrap()
        .iter()
        .copied()
        .collect()
}

#[test]
fn unique_returns_sorted_distinct_values() {
    let a = f64_arr(&[3.0, 1.0, 2.0, 1.0, 3.0, 4.0]);
    let res = unique(&a, false, false, false, None, true, None, None).unwrap();
    assert_eq!(data(&res.values), vec![1.0, 2.0, 3.0, 4.0]);
}
