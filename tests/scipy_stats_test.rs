//! `jax.scipy.stats.bernoulli` over host arrays.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::scipy::stats::bernoulli;

fn arr(values: Vec<f32>) -> CoreIrValue {
    Arc::new(HostArray::from_vec_f32(values)) as CoreIrValue
}

fn scalar(value: f32) -> CoreIrValue {
    arr(vec![value])
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray");
    match host.storage() {
        HostStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn logpmf_and_pmf_follow_the_bernoulli_support() {
    let k = arr(vec![0.0, 1.0, 0.5, 2.0]);
    let p = scalar(0.3);
    let loc = scalar(0.0);
    let logpmf = bernoulli::logpmf(&k, &p, &loc).unwrap();
    let values = f32_data(&logpmf);
    assert!((values[0] - 0.7_f32.ln()).abs() < 1e-6);
    assert!((values[1] - 0.3_f32.ln()).abs() < 1e-6);
    assert_eq!(values[2], f32::NEG_INFINITY);
    assert_eq!(values[3], f32::NEG_INFINITY);

    let pmf = f32_data(&bernoulli::pmf(&k, &p, &loc).unwrap());
    assert!((pmf[0] - 0.7).abs() < 1e-6);
    assert!((pmf[1] - 0.3).abs() < 1e-6);
    assert_eq!(pmf[2], 0.0);
    assert_eq!(pmf[3], 0.0);

    // `loc` shifts the support.
    let shifted = bernoulli::logpmf(&arr(vec![1.0, 2.0]), &p, &scalar(1.0)).unwrap();
    let shifted = f32_data(&shifted);
    assert!((shifted[0] - 0.7_f32.ln()).abs() < 1e-6);
    assert!((shifted[1] - 0.3_f32.ln()).abs() < 1e-6);
}

#[test]
fn cdf_and_ppf_cover_bounds_and_invalid_parameters() {
    let k = arr(vec![-0.5, 0.0, 0.5, 1.0, 2.0, f32::NAN]);
    let p = scalar(0.3);
    let cdf = f32_data(&bernoulli::cdf(&k, &p).unwrap());
    assert_eq!(cdf[..5], [0.0, 0.7, 0.7, 1.0, 1.0]);
    assert!(cdf[5].is_nan());

    let invalid = f32_data(&bernoulli::cdf(&arr(vec![0.0]), &scalar(1.5)).unwrap());
    assert!(invalid[0].is_nan());

    let q = arr(vec![0.0, 0.5, 0.69, 0.71, 1.0, 1.5]);
    let ppf = f32_data(&bernoulli::ppf(&q, &p).unwrap());
    assert_eq!(ppf[..5], [0.0, 0.0, 0.0, 1.0, 1.0]);
    assert!(ppf[5].is_nan());
}
