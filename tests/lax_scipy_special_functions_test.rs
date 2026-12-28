//! Port of `jax/tests/lax_scipy_special_functions_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::special::{erf, erfc, expit, gammaln, logit};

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
fn special_identities_hold() {
    let x = f64_arr(vec![0.0, 1.0, -1.0]);
    let e = data(&erf(&x).unwrap());
    let ec = data(&erfc(&x).unwrap());
    for (a, b) in e.iter().zip(ec.iter()) {
        assert!((a + b - 1.0).abs() < 1e-10);
    }

    let sig = expit(&x).unwrap();
    let rt = data(&logit(&sig).unwrap());
    for (a, b) in rt.iter().zip([0.0, 1.0, -1.0].iter()) {
        assert!((a - b).abs() < 1e-10);
    }

    let g = data(&gammaln(&f64_arr(vec![1.0, 2.0, 5.0])).unwrap());
    assert!(g[0].abs() < 1e-10);
    assert!(g[1].abs() < 1e-10);
    assert!((g[2] - 24.0_f64.ln()).abs() < 1e-10);
}
