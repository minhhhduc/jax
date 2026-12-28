//! Port of `jax/tests/lax_numpy_ufuncs_test.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::ufuncs::{hypot, isinf, isnan, logaddexp, positive};
use num_complex::Complex32;

fn f64_arr(data: Vec<f64>) -> CoreIrValue {
    let dims = vec![data.len() as isize];
    Arc::new(NdArrayValue::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data_f64(value: &CoreIrValue) -> Vec<f64> {
    let host = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F64(v) => v.clone(),
        NdArrayStorage::F32(v) => v.iter().map(|&x| x as f64).collect(),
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

#[test]
fn hypot_contract_is_stable_and_rejects_complex_inputs() {
    let left = f64_arr(vec![3.0e200]);
    let right = f64_arr(vec![4.0e200]);
    let result = data_f64(&hypot(&left, &right).unwrap());
    assert!((result[0] - 5.0e200).abs() / 5.0e200 < 1e-15);

    let complex = Arc::new(NdArrayValue::from_vec_c64(vec![Complex32::new(3.0, 4.0)]))
        as CoreIrValue;
    let error = hypot(&complex, &left).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    assert!(error.to_string().contains("not well defined for complex-valued inputs"));
}
