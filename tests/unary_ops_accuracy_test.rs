//! Port of `jax/tests/unary_ops_accuracy_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::special::{bessel_i0e, bessel_i1e, ndtr, ndtri};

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
fn ndtr_ndtri_roundtrip_and_bessel_zero() {
    let p = f64_arr(vec![0.1, 0.5, 0.9]);
    let z = ndtri(&p).unwrap();
    let p_rt = data(&ndtr(&z).unwrap());
    for (a, b) in p_rt.iter().zip([0.1, 0.5, 0.9].iter()) {
        assert!((a - b).abs() < 1e-8, "{a} != {b}");
    }

    let i0 = data(&bessel_i0e(&f64_arr(vec![0.0])).unwrap());
    let i1 = data(&bessel_i1e(&f64_arr(vec![0.0])).unwrap());
    assert!((i0[0] - 1.0).abs() < 1e-10);
    assert!(i1[0].abs() < 1e-10);
}
