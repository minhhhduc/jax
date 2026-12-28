//! Port of `jax/tests/lax_numpy_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::ufuncs::{isfinite, square};

fn f64_arr(data: Vec<f64>) -> CoreIrValue {
    let dims = vec![data.len() as isize];
    Arc::new(NdArrayValue::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data_f64(value: &CoreIrValue) -> Vec<f64> {
    let host = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F64(v) => v.clone(),
        other => panic!("expected f64, got {other:?}"),
    }
}

#[test]
fn numpy_square_and_isfinite_work_on_ndarray_hosts() {
    let a = f64_arr(vec![-2.0, 0.0, 3.0]);
    assert_eq!(data_f64(&square(&a).unwrap()), vec![4.0, 0.0, 9.0]);
    assert!(isfinite(&a).is_ok());
}
