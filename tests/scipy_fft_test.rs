use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::scipy::fft;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(HostArray::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray");
    match host.storage() {
        HostStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn close(actual: f32, expected: f32) {
    assert!((actual - expected).abs() <= 1e-4, "{actual} != {expected}");
}

#[test]
fn dct_and_idct_round_trip() {
    // Unnormalised DCT-II: y_k = 2 * sum_n x_n cos(pi k (2n+1) / 2N), which is
    // the transform the source's rfft construction evaluates.
    let x = arr(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let transformed = data(&fft::dct(&x, 2, None, -1, None).unwrap());
    close(transformed[0], 20.0);
    close(transformed[1], -6.308_644);
    close(transformed[2], 0.0);
    close(transformed[3], -0.448_341);
    let restored =
        data(&fft::idct(&fft::dct(&x, 2, None, -1, None).unwrap(), 2, None, -1, None).unwrap());
    for (actual, expected) in restored.iter().zip([1.0, 2.0, 3.0, 4.0].iter()) {
        close(*actual, *expected);
    }

    // Orthonormal transform is its own inverse (via the transpose).
    let ortho = fft::dct(&x, 2, None, -1, Some("ortho")).unwrap();
    let values = data(&ortho);
    close(values[0], 10.0 / 2.0);
    let restored = data(&fft::idct(&ortho, 2, None, -1, Some("ortho")).unwrap());
    for (actual, expected) in restored.iter().zip([1.0, 2.0, 3.0, 4.0].iter()) {
        close(*actual, *expected);
    }

    // n truncates or zero-pads.
    let truncated = data(&fft::dct(&x, 2, Some(2), -1, None).unwrap());
    close(truncated[0], 6.0);
    let padded = data(&fft::dct(&x, 2, Some(6), -1, None).unwrap());
    assert_eq!(padded.len(), 6);

    // Invalid type and norm are rejected.
    assert!(fft::dct(&x, 3, None, -1, None).is_err());
    assert!(fft::dct(&x, 2, None, -1, Some("bogus")).is_err());
    assert!(fft::dct(&x, 2, None, -1, Some("none")).is_err());
}

#[test]
fn dctn_transforms_each_axis() {
    let matrix = arr(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let transformed = fft::dctn(&matrix, 2, None, None, None).unwrap();
    let host = (&*transformed as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray");
    assert_eq!(host.shape(), &[2, 3]);
    let values = data(&transformed);
    // Axes compose in order (0 then 1): 2 * 2 * sum for entry 0.
    close(values[0], 84.0);
    let restored = data(&fft::idctn(&transformed, 2, None, None, None).unwrap());
    for (actual, expected) in restored.iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0].iter()) {
        close(*actual, *expected);
    }
}

#[test]
fn dst_and_dstn_round_trip() {
    let x = arr(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let transformed = fft::dst(&x, 2, None, -1, None).unwrap();
    let restored = data(&fft::idst(&transformed, 2, None, -1, None).unwrap());
    for (actual, expected) in restored.iter().zip([1.0, 2.0, 3.0, 4.0].iter()) {
        close(*actual, *expected);
    }

    let ortho = fft::dst(&x, 2, None, -1, Some("ortho")).unwrap();
    let ortho_back = data(&fft::idst(&ortho, 2, None, -1, Some("ortho")).unwrap());
    for (actual, expected) in ortho_back.iter().zip([1.0, 2.0, 3.0, 4.0].iter()) {
        close(*actual, *expected);
    }

    let matrix = arr(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let m_t = fft::dstn(&matrix, 2, None, None, None).unwrap();
    let m_back = data(&fft::idstn(&m_t, 2, None, None, None).unwrap());
    for (actual, expected) in m_back.iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0].iter()) {
        close(*actual, *expected);
    }

    assert!(fft::dst(&x, 3, None, -1, None).is_err());
}
