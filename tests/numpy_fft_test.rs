use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::numpy::fft;

fn arr_f32(data: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(data)) as CoreIrValue
}

fn data_f32(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn data_c64(value: &CoreIrValue) -> Vec<num_complex::Complex32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::C64(values) => values.clone(),
        other => panic!("expected c64 storage, got {other:?}"),
    }
}

#[test]
fn fft_ifft_and_rfft_irfft_round_trip() {
    let x = arr_f32(vec![1.0, 2.0, 3.0, 4.0]);
    let spec = fft::fft(&x, None, "backward").unwrap();
    let back = data_c64(&fft::ifft(&spec, None, "backward").unwrap());
    for (actual, expected) in back.iter().zip([1.0f32, 2.0, 3.0, 4.0]) {
        assert!((actual.re - expected).abs() < 1e-4, "{actual:?}");
        assert!(actual.im.abs() < 1e-4, "{actual:?}");
    }

    let rspec = fft::rfft(&x, None, "backward").unwrap();
    assert_eq!(data_c64(&rspec).len(), 3);
    let rback = data_f32(&fft::irfft(&rspec, Some(4), "backward").unwrap());
    for (actual, expected) in rback.iter().zip([1.0f32, 2.0, 3.0, 4.0]) {
        assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
    }

    assert_eq!(fft::fftfreq(4, 0.25), vec![0.0, 1.0, -2.0, -1.0]);
    assert_eq!(fft::rfftfreq(4, 0.25), vec![0.0, 1.0, 2.0]);

    let odd = arr_f32(vec![0.0, 1.0, 2.0, -2.0, -1.0]);
    let shifted = fft::fftshift(&odd).unwrap();
    assert_eq!(data_f32(&shifted), vec![-2.0, -1.0, 0.0, 1.0, 2.0]);
    let unshifted = fft::ifftshift(&shifted).unwrap();
    assert_eq!(data_f32(&unshifted), vec![0.0, 1.0, 2.0, -2.0, -1.0]);
}

#[test]
fn fft_shift_contract_returns_scalar_unchanged() {
    let scalar = Arc::new(
        NdArrayValue::from_vec_f32(vec![1.0])
            .reshape(&[])
            .unwrap(),
    ) as CoreIrValue;
    let out = fft::fftshift(&scalar).unwrap();
    let iout = fft::ifftshift(&scalar).unwrap();
    assert_eq!(data_f32(&out), vec![1.0]);
    assert_eq!(data_f32(&iout), vec![1.0]);
}
