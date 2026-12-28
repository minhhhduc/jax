//! Port of `jax/tests/lax_numpy_reducers_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::reductions::{max, mean, min, prod, sum};

fn f64_arr(data: Vec<f64>) -> CoreIrValue {
    let dims = vec![data.len() as isize];
    Arc::new(NdArrayValue::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn scalar(value: &CoreIrValue) -> f64 {
    let host = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F64(v) => v[0],
        NdArrayStorage::F32(v) => v[0] as f64,
        other => panic!("expected float storage, got {other:?}"),
    }
}

#[test]
fn reducers_compute_sum_prod_min_max_mean() {
    let a = f64_arr(vec![1.0, 2.0, 3.0, 4.0]);
    assert!((scalar(&sum(&a, None, false).unwrap()) - 10.0).abs() < 1e-12);
    assert!((scalar(&prod(&a, None, false).unwrap()) - 24.0).abs() < 1e-12);
    assert!((scalar(&min(&a, None, false).unwrap()) - 1.0).abs() < 1e-12);
    assert!((scalar(&max(&a, None, false).unwrap()) - 4.0).abs() < 1e-12);
    assert!((scalar(&mean(&a, None, false).unwrap()) - 2.5).abs() < 1e-12);
}
