use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::third_party::scipy::interpolate::RegularGridInterpolator;
use jax::_src::third_party::scipy::linalg::{funm, funm_default};
use jax::_src::third_party::scipy::signal_helper::{_median_bias, _triage_segments, WindowSpec};
use jax::_src::third_party::scipy::special::{fresnel, sincospisquaredhalf};

fn host(shape: Vec<usize>, storage: NdArrayStorage) -> CoreIrValue {
    Arc::new(NdArrayValue::from_storage(shape, storage).unwrap()) as CoreIrValue
}

fn as_host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap()
}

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
    let input = host(vec![2, 2], NdArrayStorage::F64(vec![1.0, 0.0, 0.0, 2.0]));
    let result = funm(&input, |value| value.exp(), false).unwrap();
    assert!(result.error.is_some());
    let NdArrayStorage::C128(values) = as_host(&result.value).storage() else {
        panic!("funm must return a complex host matrix")
    };
    assert!((values[0].re - 1.0_f64.exp()).abs() < 1e-12);
    assert!((values[3].re - 2.0_f64.exp()).abs() < 1e-12);
    assert!(
        funm_default(&input, |value| value.exp())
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

#[test]
fn special_helpers_return_source_order_and_dtype() {
    let input = host(vec![1], NdArrayStorage::F64(vec![0.5]));
    let (sinpi, cospi) = sincospisquaredhalf(&input).unwrap();
    let NdArrayStorage::F64(sin_values) = as_host(&sinpi).storage() else {
        panic!("sincospisquaredhalf must preserve f64")
    };
    let NdArrayStorage::F64(cos_values) = as_host(&cospi).storage() else {
        panic!("sincospisquaredhalf must preserve f64")
    };
    assert!((sin_values[0] - (std::f64::consts::PI / 8.0).sin()).abs() < 1e-12);
    assert!((cos_values[0] - (std::f64::consts::PI / 8.0).cos()).abs() < 1e-12);

    let (s, c) = fresnel(&input).unwrap();
    let NdArrayStorage::F64(s_values) = as_host(&s).storage() else {
        panic!("fresnel must preserve f64")
    };
    let NdArrayStorage::F64(c_values) = as_host(&c).storage() else {
        panic!("fresnel must preserve f64")
    };
    assert!((s_values[0] - 0.06473243285999929).abs() < 1e-10);
    assert!((c_values[0] - 0.4923442258714464).abs() < 1e-10);
}

#[test]
fn fresnel_promotes_integer_inputs_like_promote_args_inexact() {
    let input = host(vec![2], NdArrayStorage::I32(vec![0, 1]));
    let (s, c) = fresnel(&input).unwrap();
    assert!(matches!(as_host(&s).storage(), NdArrayStorage::F32(_)));
    assert!(matches!(as_host(&c).storage(), NdArrayStorage::F32(_)));
    assert!(sincospisquaredhalf(&input).is_err());
}
