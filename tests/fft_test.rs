//! Port of `jax/tests/fft_test.py` (DCT/IDCT roundtrip via SIMD rustfft).

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::fft::{FftType, fft};
use jax::scipy::fft::{dct, idct};

fn arr(data: Vec<f32>) -> CoreIrValue {
    let dims = vec![data.len() as isize];
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F32(v) => v.clone(),
        other => panic!("expected f32, got {other:?}"),
    }
}

#[test]
fn dct_idct_roundtrip_recovers_signal() {
    let input = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let x = arr(input.clone());
    let y = dct(&x, 2, None, -1, Some("ortho")).unwrap();
    let z = idct(&y, 2, None, -1, Some("ortho")).unwrap();
    for (a, b) in data(&z).iter().zip(input.iter()) {
        assert!((a - b).abs() < 1e-4, "{a} != {b}");
    }
}

#[test]
fn lax_fft_contract_and_multidim_shapes() {
    let input = Arc::new(NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])) as CoreIrValue;
    let spectrum = fft(&input, FftType::RFFT, &[4]).unwrap();
    let host = (&*spectrum as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    assert_eq!(host.shape(), &[3]);
    let NdArrayStorage::C64(values) = host.storage() else {
        panic!("RFFT should return complex64 for float32 input");
    };
    assert!((values[0].re - 10.0).abs() < 1e-5);

    let matrix = Arc::new(NdArrayValue::from_vec_f32((0..8).map(|v| v as f32).collect()))
        .reshape(&[2, 4])
        .unwrap();
    let result = fft(&(Arc::new(matrix) as CoreIrValue), FftType::FFT, &[2, 4]).unwrap();
    let result = (&*result as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(result.shape(), &[2, 4]);
    assert!(fft(&input, FftType::FFT, &[3]).is_err());
}
