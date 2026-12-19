//! Port of `jax/tests/lax_numpy_ufuncs_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::numpy::ufuncs::{isinf, isnan, logaddexp, positive};

fn f64_arr(data: Vec<f64>) -> CoreIrValue {
    let dims = vec![data.len() as isize];
    Arc::new(HostArray::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data_f64(value: &CoreIrValue) -> Vec<f64> {
    let host = (&**value as &dyn Any).downcast_ref::<HostArray>().unwrap();
    match host.storage() {
        HostStorage::F64(v) => v.clone(),
        HostStorage::F32(v) => v.iter().map(|&x| x as f64).collect(),
        other => panic!("expected float, got {other:?}"),
    }
}

#[test]
fn ufuncs_logaddexp_positive_isnan_isinf() {
    let a = f64_arr(vec![0.0, 1.0]);
    let b = f64_arr(vec![0.0, 1.0]);
    let lae = data_f64(&logaddexp(&a, &b).unwrap());
    assert!((lae[0] - 2.0_f64.ln()).abs() < 1e-5);
    assert!((lae[1] - (1.0 + 2.0_f64.ln())).abs() < 1e-5);
    assert_eq!(data_f64(&positive(&a).unwrap()), vec![0.0, 1.0]);
    assert!(isnan(&f64_arr(vec![f64::NAN])).is_ok());
    assert!(isinf(&f64_arr(vec![f64::INFINITY])).is_ok());
}
