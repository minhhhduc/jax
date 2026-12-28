use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::stats::multivariate_normal;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn int_arr(shape: &[usize], data: Vec<i32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_storage(shape.to_vec(), NdArrayStorage::I32(data)).unwrap())
        as CoreIrValue
}

fn scalar_val(value: &CoreIrValue) -> f32 {
    let h = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match h.storage() {
        NdArrayStorage::F32(v) => v[0],
        other => panic!("expected f32 scalar, got {other:?}"),
    }
}

fn f32_values(value: &CoreIrValue) -> Vec<f32> {
    let h = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match h.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 array, got {other:?}"),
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

    let batch_x = arr(&[2, 2], vec![0.0, 0.0, 1.0, 0.0]);
    let batch_lp = multivariate_normal::logpdf(&batch_x, &mean, &cov, false).unwrap();
    let batch_values = f32_values(&batch_lp);
    assert_eq!(batch_values.len(), 2);
    assert!((batch_values[0] - expected_lp).abs() < 1e-5);
    assert!((batch_values[1] - (expected_lp - 0.5)).abs() < 1e-5);

    let scalar_mean = arr(&[], vec![0.0]);
    let scalar_cov = arr(&[], vec![1.0]);
    let scalar_branch =
        multivariate_normal::logpdf(&arr(&[2], vec![0.0, 1.0]), &scalar_mean, &scalar_cov, false)
            .unwrap();
    let scalar_values = f32_values(&scalar_branch);
    let scalar_expected = -0.5 * (2.0f32 * std::f32::consts::PI).ln();
    assert_eq!(scalar_values.len(), 2);
    assert!((scalar_values[0] - scalar_expected).abs() < 1e-5);
    assert!((scalar_values[1] - (scalar_expected - 0.5)).abs() < 1e-5);

    let integer_lp = multivariate_normal::logpdf(
        &int_arr(&[2], vec![0, 0]),
        &int_arr(&[2], vec![0, 0]),
        &int_arr(&[2, 2], vec![1, 0, 0, 1]),
        false,
    )
    .unwrap();
    assert!((scalar_val(&integer_lp) - expected_lp).abs() < 1e-5);

    assert!(multivariate_normal::logpdf(&x, &mean, &cov, true).is_err());
    assert!(multivariate_normal::logpdf(&x, &mean, &arr(&[3, 3], vec![1.0; 9]), false).is_err());
}
