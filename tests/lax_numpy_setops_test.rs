//! Port of `jax/tests/lax_numpy_setops_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::setops::unique;

fn f64_arr(data: Vec<f64>) -> CoreIrValue {
    let dims = vec![data.len() as isize];
    Arc::new(NdArrayValue::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f64> {
    let host = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F64(v) => v.clone(),
        other => panic!("expected f64, got {other:?}"),
    }
}

#[test]
fn unique_returns_sorted_distinct_values() {
    let a = f64_arr(vec![3.0, 1.0, 2.0, 1.0, 3.0, 4.0]);
    let res = unique(&a, false, false, false, None, true, None, None).unwrap();
    assert_eq!(data(&res.values), vec![1.0, 2.0, 3.0, 4.0]);
}
