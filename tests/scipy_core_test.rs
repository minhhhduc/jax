use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::stats::core;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    match host(value).storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    match host(value).storage() {
        NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    }
}

fn close(actual: f32, expected: f32) {
    assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
}

#[test]
fn rankdata_matches_docstrings_and_methods() {
    let x = arr(&[3], vec![10.0, 30.0, 20.0]);
    let ranks = core::rankdata(&x, "average", None).unwrap();
    assert_eq!(f32_data(&ranks), vec![1.0, 3.0, 2.0]);

    let tied = arr(&[4], vec![1.0, 3.0, 2.0, 3.0]);
    assert_eq!(
        f32_data(&core::rankdata(&tied, "average", None).unwrap()),
        vec![1.0, 3.5, 2.0, 3.5]
    );
    assert_eq!(
        f32_data(&core::rankdata(&tied, "min", None).unwrap()),
        vec![1.0, 3.0, 2.0, 3.0]
    );
    assert_eq!(
        f32_data(&core::rankdata(&tied, "max", None).unwrap()),
        vec![1.0, 4.0, 2.0, 4.0]
    );
    assert_eq!(
        f32_data(&core::rankdata(&tied, "dense", None).unwrap()),
        vec![1.0, 3.0, 2.0, 3.0]
    );
    assert_eq!(
        f32_data(&core::rankdata(&tied, "ordinal", None).unwrap()),
        vec![1.0, 3.0, 2.0, 4.0]
    );

    // NaN propagates to every entry.
    let with_nan = arr(&[3], vec![1.0, f32::NAN, 2.0]);
    assert!(
        f32_data(&core::rankdata(&with_nan, "average", None).unwrap())
            .iter()
            .all(|value| value.is_nan())
    );

    // Per-axis ranking keeps the input shape.
    let matrix = arr(&[2, 3], vec![10.0, 30.0, 20.0, 1.0, 3.0, 2.0]);
    let ranks = core::rankdata(&matrix, "average", Some(1)).unwrap();
    assert_eq!(host(&ranks).shape(), &[2, 3]);
    assert_eq!(f32_data(&ranks), vec![1.0, 3.0, 2.0, 1.0, 3.0, 2.0]);

    assert!(core::rankdata(&x, "bogus", None).is_err());
}

#[test]
fn mode_and_sem_match_reference_values() {
    let x = arr(&[9], vec![2.0, 4.0, 1.0, 1.0, 3.0, 4.0, 4.0, 2.0, 3.0]);
    let result = core::mode(&x, Some(0), "propagate", false).unwrap();
    assert_eq!(f32_data(&result.mode), vec![4.0]);
    assert_eq!(i32_data(&result.count), vec![3]);

    // Along axis 1 the counts are per row, and keepdims keeps the axis.
    let matrix = arr(&[2, 3], vec![1.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
    let result = core::mode(&matrix, Some(1), "propagate", false).unwrap();
    assert_eq!(host(&result.mode).shape(), &[2]);
    assert_eq!(f32_data(&result.mode), vec![2.0, 3.0]);
    assert_eq!(i32_data(&result.count), vec![2, 3]);
    let keep = core::mode(&matrix, Some(1), "propagate", true).unwrap();
    assert_eq!(host(&keep.mode).shape(), &[2, 1]);
    assert_eq!(host(&keep.count).shape(), &[2, 1]);

    let flattened = core::mode(&matrix, None, "propagate", false).unwrap();
    assert!(host(&flattened.mode).shape().is_empty());
    assert_eq!(f32_data(&flattened.mode), vec![3.0]);
    assert_eq!(i32_data(&flattened.count), vec![3]);
    let flattened_keep = core::mode(&matrix, None, "propagate", true).unwrap();
    assert_eq!(host(&flattened_keep.mode).shape(), &[1, 1]);
    assert_eq!(host(&flattened_keep.count).shape(), &[1, 1]);

    let scalar = arr(&[], vec![7.0]);
    let scalar_mode = core::mode(&scalar, Some(0), "propagate", false).unwrap();
    assert!(host(&scalar_mode.mode).shape().is_empty());
    assert_eq!(f32_data(&scalar_mode.mode), vec![7.0]);
    assert!(core::mode(&matrix, Some(2), "propagate", false).is_err());

    assert!(core::mode(&x, Some(0), "omit", false).is_err());

    // sem: standard error with ddof=1.
    let data = arr(&[8], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let full = core::sem(&data, None, 1.0, "propagate", false).unwrap();
    close(f32_data(&full)[0], (6.0f32).sqrt() / (8.0f32).sqrt());

    let rows = arr(&[2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let per_row = core::sem(&rows, Some(1), 1.0, "propagate", false).unwrap();
    assert_eq!(f32_data(&per_row), vec![(5.0f32 / 3.0).sqrt() / 2.0; 2]);
    let kept = core::sem(&rows, Some(1), 1.0, "propagate", true).unwrap();
    assert_eq!(host(&kept).shape(), &[2, 1]);

    // NaN handling: propagate yields NaN, omit drops the NaNs.
    let with_nan = arr(&[3], vec![1.0, 2.0, f32::NAN]);
    let propagated = core::sem(&with_nan, None, 1.0, "propagate", false).unwrap();
    assert!(f32_data(&propagated)[0].is_nan());
    let omitted = core::sem(&with_nan, None, 1.0, "omit", false).unwrap();
    close(f32_data(&omitted)[0], 0.5);
    assert!(core::sem(&rows, None, 1.0, "raise", false).is_err());

    let integer = Arc::new(NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![1, 2])).unwrap())
        as CoreIrValue;
    assert!(matches!(
        host(&core::sem(&integer, None, 1.0, "propagate", false).unwrap()).storage(),
        NdArrayStorage::F32(_)
    ));
}
