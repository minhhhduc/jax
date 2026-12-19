//! Port of `jax/tests/fft_test.py` (DCT/IDCT roundtrip via SIMD rustfft).

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::scipy::fft::{dct, idct};

fn arr(data: Vec<f32>) -> CoreIrValue {
    let dims = vec![data.len() as isize];
    Arc::new(HostArray::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any).downcast_ref::<HostArray>().unwrap();
    match host.storage() {
        HostStorage::F32(v) => v.clone(),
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
