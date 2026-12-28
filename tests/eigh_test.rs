//! Port of `jax/tests/eigh_test.py` (symmetric eigendecomposition via faer).

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::linalg::eigh;

fn f64_arr(shape: &[usize], data: Vec<f64>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
    Arc::new(NdArrayValue::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f64> {
    let any = &**value as &dyn Any;
    let host = if let Some(host) = any.downcast_ref::<NdArrayValue>() {
        host.clone()
    } else if let Some(array) = any.downcast_ref::<jax::_src::array::Array>() {
        array.to_host().unwrap()
    } else {
        panic!("expected host or device array");
    };
    match host.storage() {
        NdArrayStorage::F64(v) => v.clone(),
        other => panic!("expected f64, got {other:?}"),
    }
}

#[test]
fn eigh_computes_ascending_eigenvalues_for_symmetric_matrix() {
    let a = f64_arr(&[2, 2], vec![2.0, 1.0, 1.0, 2.0]);
    let (w, _v) = eigh(&a, None, true, true).unwrap();
    let vals = data(&w);
    assert_eq!(vals.len(), 2);
    assert!((vals[0] - 1.0).abs() < 1e-9);
    assert!((vals[1] - 3.0).abs() < 1e-9);
}
