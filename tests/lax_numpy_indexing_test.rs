//! Port of `jax/tests/lax_numpy_indexing_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::indexing::{put_along_axis, roll};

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
fn roll_shifts_elements_cyclically() {
    let a = f64_arr(vec![1.0, 2.0, 3.0, 4.0]);
    let r = roll(&a, &[1], Some(&[0])).unwrap();
    assert_eq!(data(&r), vec![4.0, 1.0, 2.0, 3.0]);
}

#[test]
fn put_along_axis_contract_rejects_non_integer_indices_and_empty_values() {
    let a = Arc::new(
        NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0])
            .reshape(&[2, 2])
            .unwrap(),
    ) as CoreIrValue;
    let float_indices = Arc::new(
        NdArrayValue::from_vec_f32(vec![0.0, 1.0])
            .reshape(&[2, 1])
            .unwrap(),
    ) as CoreIrValue;
    let values = Arc::new(NdArrayValue::from_vec_f64(vec![9.0, 8.0])) as CoreIrValue;
    assert!(put_along_axis(&a, &float_indices, &values, 1).is_err());

    let int_indices = Arc::new(
        NdArrayValue::from_vec_i32(vec![0, 1])
            .reshape(&[2, 1])
            .unwrap(),
    ) as CoreIrValue;
    let empty_values = Arc::new(NdArrayValue::from_vec_f64(Vec::new())) as CoreIrValue;
    assert!(put_along_axis(&a, &int_indices, &empty_values, 1).is_err());
}
