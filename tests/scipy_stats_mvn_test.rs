use jax::_src::array::PjrtElement;
use jax::_src::core::CoreIrValue;
use jax::_src::numpy::lax_numpy as np;
use jax::Array;
use jax::scipy::stats::multivariate_normal;
use ndarray::{ArrayD, IxDyn};

fn put<T: PjrtElement>(data: &[T], shape: &[usize]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(shape), data.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    put(&data, shape)
}

fn int_arr(shape: &[usize], data: Vec<i32>) -> CoreIrValue {
    put(&data, shape)
}

fn scalar_val(value: &CoreIrValue) -> f32 {
    f32_values(value)[0]
}

fn f32_values(value: &CoreIrValue) -> Vec<f32> {
    Array::from_core(value.clone())
        .unwrap()
        .to_host::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect()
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
