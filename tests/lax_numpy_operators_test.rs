//! Port of `jax/tests/lax_numpy_operators_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::lax_numpy::{concatenate, expand_dims, reshape, squeeze, stack, transpose};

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
fn reshape_expand_squeeze_concat_and_stack() {
    let a = f64_arr(&[2], vec![1.0, 2.0]);
    let b = f64_arr(&[2], vec![3.0, 4.0]);
    let r = reshape(&a, &[1, 2]).unwrap();
    let s = squeeze(&r, Some(&[0])).unwrap();
    assert_eq!(data_f64(&s), vec![1.0, 2.0]);

    let e = expand_dims(&a, 0).unwrap();
    assert_eq!(data_f64(&e), vec![1.0, 2.0]);

    let c = concatenate(&[a.clone(), b.clone()], 0).unwrap();
    assert_eq!(data_f64(&c), vec![1.0, 2.0, 3.0, 4.0]);

    let st = stack(&[a, b], 0).unwrap();
    assert_eq!(data_f64(&st), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn lax_numpy_shape_contracts_reject_duplicate_axes_and_incompatible_concat() {
    let matrix = f64_arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    assert!(transpose(&matrix, Some(&[0, 0])).is_err());
    assert!(squeeze(&matrix, Some(&[0, 0])).is_err());

    let other = f64_arr(&[2, 3], vec![0.0; 6]);
    assert!(concatenate(&[matrix, other], 0).is_err());
}
