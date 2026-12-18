use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::scipy::stats::multivariate_normal;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
    Arc::new(HostArray::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn scalar_val(value: &CoreIrValue) -> f32 {
    let h = (&**value as &dyn Any).downcast_ref::<HostArray>().unwrap();
    match h.storage() {
        HostStorage::F32(v) => v[0],
        other => panic!("expected f32 scalar, got {other:?}"),
    }
}

#[test]
fn mvn_logpdf_and_pdf_match_analytic_values() {
    let x = arr(&[2], vec![0.0, 0.0]);
    let mean = arr(&[2], vec![0.0, 0.0]);
    let cov = arr(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);
    let lp = scalar_val(&multivariate_normal::logpdf(&x, &mean, &cov, false).unwrap());
    let expected_lp = -(2.0f32 * std::f32::consts::PI).ln();
    assert!((lp - expected_lp).abs() < 1e-5, "{lp} != {expected_lp}");

    let p = scalar_val(&multivariate_normal::pdf(&x, &mean, &cov).unwrap());
    assert!((p - expected_lp.exp()).abs() < 1e-5);

    assert!(multivariate_normal::logpdf(&x, &mean, &cov, true).is_err());
    assert!(multivariate_normal::logpdf(&x, &mean, &arr(&[3, 3], vec![1.0; 9]), false).is_err());
}
