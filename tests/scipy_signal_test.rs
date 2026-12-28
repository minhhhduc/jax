use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::signal;

fn arr(data: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(data)) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn convolve_and_correlate_modes() {
    let a = arr(vec![1.0, 2.0, 3.0]);
    let b = arr(vec![0.0, 1.0, 0.5]);

    assert_eq!(
        data(&signal::convolve(&a, &b, "full").unwrap()),
        vec![0.0, 1.0, 2.5, 4.0, 1.5]
    );
    assert_eq!(
        data(&signal::convolve(&a, &b, "same").unwrap()),
        vec![1.0, 2.5, 4.0]
    );
    assert_eq!(
        data(&signal::convolve(&a, &b, "valid").unwrap()),
        vec![2.5]
    );

    assert_eq!(
        data(&signal::correlate(&a, &b, "full").unwrap()),
        vec![0.5, 2.0, 3.5, 3.0, 0.0]
    );
    assert!(signal::convolve(&a, &b, "invalid").is_err());
}

#[test]
fn detrend_linear_removes_exact_line() {
    let line: Vec<f64> = (0..5).map(|i| 2.0 * i as f64 + 3.0).collect();
    let d = signal::detrend_linear(&line);
    assert!(d.iter().all(|&v| v.abs() < 1e-12));
}
