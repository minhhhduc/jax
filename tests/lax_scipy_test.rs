//! Port of `jax/tests/lax_scipy_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::linalg::{expm, frobenius_norm, outer, trace_square};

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
fn expm_zero_is_identity_and_helpers_match() {
    let zero = f64_arr(&[2, 2], vec![0.0; 4]);
    let res = data(&expm(&zero).unwrap());
    assert!((res[0] - 1.0).abs() < 1e-12);
    assert!(res[1].abs() < 1e-12);
    assert!(res[2].abs() < 1e-12);
    assert!((res[3] - 1.0).abs() < 1e-12);

    assert!((trace_square(&[1.0, 2.0, 3.0, 4.0], 2).unwrap() - 5.0).abs() < 1e-12);
    assert!((frobenius_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
    assert_eq!(outer(&[1.0, 2.0], &[3.0, 4.0]), vec![3.0, 4.0, 6.0, 8.0]);
}
