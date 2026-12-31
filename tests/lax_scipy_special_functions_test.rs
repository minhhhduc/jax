//! Port of `jax/tests/lax_scipy_special_functions_test.py`.

use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::numpy::lax_numpy as np;
use jax::scipy::special::{erf, erfc, expit, gammaln, logit};
use jax::Array;

fn f64_arr(data: &[f64]) -> CoreIrValue {
    np::asarray(ndarray::ArrayView1::from(data).into_dyn()).unwrap()
}

#[track_caller]
fn data(result: Result<CoreIrValue, CoreIrError>) -> Vec<f64> {
    let host = Array::from_core(result.unwrap())
        .unwrap()
        .to_host::<f64>()
        .unwrap();
    host.iter().copied().collect()
}

#[test]
fn special_identities_hold() {
    let x = f64_arr(&[0.0, 1.0, -1.0]);
    let e = data(erf(&x));
    let ec = data(erfc(&x));
    for (a, b) in e.iter().zip(ec.iter()) {
        assert!((a + b - 1.0).abs() < 1e-10);
    }

    let sig = expit(&x).unwrap();
    let rt = data(logit(&sig));
    for (a, b) in rt.iter().zip([0.0, 1.0, -1.0].iter()) {
        assert!((a - b).abs() < 1e-10);
    }

    let g = data(gammaln(&f64_arr(&[1.0, 2.0, 5.0])));
    assert!(g[0].abs() < 1e-10);
    assert!(g[1].abs() < 1e-10);
    assert!((g[2] - 24.0_f64.ln()).abs() < 1e-10);
}
