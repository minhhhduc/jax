//! Port of `jax/tests/lax_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::lax_numpy::{broadcast_to, transpose};

fn f64_arr(shape: &[usize], data: Vec<f64>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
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
fn lax_transpose_and_broadcast_to_match_reference() {
    let a = f64_arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let t = transpose(&a, None).unwrap();
    assert_eq!(data_f64(&t), vec![1.0, 3.0, 2.0, 4.0]);

    let v = f64_arr(&[2], vec![5.0, 6.0]);
    let b = broadcast_to(&v, &[2, 2]).unwrap();
    assert_eq!(data_f64(&b), vec![5.0, 6.0, 5.0, 6.0]);
}
