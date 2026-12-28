//! Port of `jax/tests/qdwh_test.py` (QR and SVD factorizations via faer).

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::linalg::{qr, svd};

fn f64_arr(shape: &[usize], data: Vec<f64>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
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
fn qr_and_svd_factorize_diagonal_matrix() {
    let a = f64_arr(&[2, 2], vec![3.0, 0.0, 0.0, 5.0]);
    let (_q, r) = qr(&a, "full", false).unwrap();
    let r_vals = data(&r);
    assert!((r_vals[0].abs() - 3.0).abs() < 1e-9);
    assert!((r_vals[3].abs() - 5.0).abs() < 1e-9);

    let (_u, s, _vt) = svd(&a, false, true).unwrap();
    let s_vals = data(&s);
    assert!((s_vals[0] - 5.0).abs() < 1e-9);
    assert!((s_vals[1] - 3.0).abs() < 1e-9);
}
