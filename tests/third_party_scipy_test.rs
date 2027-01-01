use jax::_src::array::PjrtElement;
use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::third_party::scipy::interpolate::RegularGridInterpolator;
use jax::_src::third_party::scipy::linalg::{funm, funm_default};
use jax::_src::third_party::scipy::signal_helper::{_median_bias, _triage_segments, WindowSpec};
use jax::_src::third_party::scipy::special::{fresnel, sincospisquaredhalf};
use jax::Array;
use jax::numpy::lax_numpy as jnp;
use ndarray::{ArrayViewD, IxDyn};

#[test]
fn regular_grid_interpolator_preserves_linear_nearest_and_fill_contracts() {
    let interpolator = RegularGridInterpolator::new(
        vec![vec![0.0, 1.0], vec![0.0, 1.0]],
        &[0.0, 1.0, 1.0, 2.0],
        &[2, 2],
        "linear",
        false,
        Some(-7.0),
    )
    .unwrap();
    assert_eq!(
        interpolator.call(&[vec![0.25, 0.5]], None).unwrap(),
        vec![0.75]
    );
    assert_eq!(
        interpolator
            .call(&[vec![0.75, 0.75], vec![-1.0, 0.5]], Some("nearest"))
            .unwrap(),
        vec![2.0, -7.0]
    );
    assert_eq!(interpolator.output_shape(3), vec![3]);

    let default_fill = RegularGridInterpolator::new_default(
        vec![vec![0.0, 1.0]],
        &[0.0, 1.0],
        &[2],
        "linear",
        false,
    )
    .unwrap();
    assert!(default_fill.call(&[vec![-1.0]], None).unwrap()[0].is_nan());
    assert!(
        RegularGridInterpolator::new(
            vec![vec![0.0, 1.0]],
            &[0.0, 1.0],
            &[2],
            "cubic",
            false,
            None,
        )
        .unwrap_err()
        .to_string()
        .contains("method 'cubic' is not defined")
    );
}

#[test]
fn funm_uses_complex_schur_and_honors_disp() {
    let input = device(&[2, 2], &[1.0_f64, 0.0, 0.0, 2.0]);
    let result = funm(&input, jax::_src::lax::lax::exp, false).unwrap();
    assert!(result.error.is_some());
    let values = Array::from_core(result.value)
        .unwrap()
        .to_host::<num_complex::Complex64>()
        .unwrap();
    assert!((values[[0, 0]].re - 1.0_f64.exp()).abs() < 1e-12);
    assert!((values[[1, 1]].re - 2.0_f64.exp()).abs() < 1e-12);
    assert!(
        funm_default(&input, jax::_src::lax::lax::exp)
            .unwrap()
            .error
            .is_none()
    );
}

#[test]
fn unsupported_window_reports_source_import_error() {
    let error = _triage_segments(
        WindowSpec::Named("blackman".to_owned()),
        Some(4),
        8,
        DType::Float64,
    )
    .expect_err("non-hann windows require scipy");
    assert_eq!(
        error.source_class(),
        Some(jax::_src::core::SourceErrorClass::ImportError)
    );
}

#[test]
fn signal_helpers_match_periodic_hann_and_median_bias() {
    let (window, nperseg) = _triage_segments(
        WindowSpec::Named("hann".to_owned()),
        Some(4),
        8,
        DType::Float64,
    )
    .unwrap();
    assert_eq!(nperseg, 4);
    assert!((window[1] - 0.5).abs() < 1e-12);
    assert!((window[2] - 1.0).abs() < 1e-12);
    assert!((_median_bias(4) - 5.0 / 6.0).abs() < 1e-12);
}

fn device<T: PjrtElement>(shape: &[usize], values: &[T]) -> CoreIrValue {
    let view = ArrayViewD::from_shape(IxDyn(shape), values).unwrap();
    jnp::asarray(view).unwrap()
}

fn read_f64(value: &CoreIrValue) -> Vec<f64> {
    let array = Array::from_core(value.clone()).unwrap();
    array.to_host::<f64>().unwrap().iter().copied().collect()
}

#[test]
fn special_helpers_return_source_order_and_dtype() {
    let input = device(&[1], &[0.5_f64]);
    let (sinpi, cospi) = sincospisquaredhalf(&input).unwrap();
    assert_eq!(
        Array::from_core(sinpi.clone()).unwrap().dtype(),
        DType::Float64
    );
    assert_eq!(
        Array::from_core(cospi.clone()).unwrap().dtype(),
        DType::Float64
    );
    let sin_values = read_f64(&sinpi);
    let cos_values = read_f64(&cospi);
    assert!((sin_values[0] - (std::f64::consts::PI / 8.0).sin()).abs() < 1e-12);
    assert!((cos_values[0] - (std::f64::consts::PI / 8.0).cos()).abs() < 1e-12);

    let (s, c) = fresnel(&input).unwrap();
    assert_eq!(Array::from_core(s.clone()).unwrap().dtype(), DType::Float64);
    assert_eq!(Array::from_core(c.clone()).unwrap().dtype(), DType::Float64);
    let s_values = read_f64(&s);
    let c_values = read_f64(&c);
    assert!((s_values[0] - 0.06473243285999929).abs() < 1e-10);
    assert!((c_values[0] - 0.4923442258714464).abs() < 1e-10);
}

#[test]
fn fresnel_promotes_integer_inputs_like_promote_args_inexact() {
    let input = device(&[2], &[0_i32, 1_i32]);
    let (s, c) = fresnel(&input).unwrap();
    assert_eq!(Array::from_core(s).unwrap().dtype(), DType::Float32);
    assert_eq!(Array::from_core(c).unwrap().dtype(), DType::Float32);
    assert!(sincospisquaredhalf(&input).is_err());
}
