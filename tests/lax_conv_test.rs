use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::lax;

fn f32_arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    host.shape().to_vec()
}

#[test]
fn conv_general_dilated_matches_direct_convolution() {
    // 1-D convolution over NHWC/HWIO: lhs = [1, 3, 1], kernel = [2, 1, 1].
    let lhs = f32_arr(&[1, 3, 1], vec![1.0, 2.0, 3.0]);
    let rhs = f32_arr(&[2, 1, 1], vec![1.0, 1.0]);
    let output = lax::conv_general_dilated(
        &lhs,
        &rhs,
        "N0C",
        "0IO",
        "N0C",
        &[1],
        &[(0, 0)],
        &[1],
        &[1],
        1,
    )
    .unwrap();
    assert_eq!(shape_of(&output), vec![1, 2, 1]);
    assert_eq!(f32_data(&output), vec![3.0, 5.0]);

    // Explicit low/high padding widens the output and pads with zeros.
    let output = lax::conv_general_dilated(
        &lhs,
        &rhs,
        "N0C",
        "0IO",
        "N0C",
        &[1],
        &[(1, 1)],
        &[1],
        &[1],
        1,
    )
    .unwrap();
    assert_eq!(shape_of(&output), vec![1, 4, 1]);
    assert_eq!(f32_data(&output), vec![1.0, 3.0, 5.0, 3.0]);

    // Channel mixing: lhs channels [a, b] with kernel weights [1, 10].
    let lhs = f32_arr(&[1, 1, 2], vec![2.0, 3.0]);
    let rhs = f32_arr(&[1, 2, 1], vec![1.0, 10.0]);
    let output = lax::conv_general_dilated(
        &lhs,
        &rhs,
        "N0C",
        "0IO",
        "N0C",
        &[1],
        &[(0, 0)],
        &[1],
        &[1],
        1,
    )
    .unwrap();
    assert_eq!(f32_data(&output), vec![32.0]);
}

#[test]
fn conv_feature_groups_and_strides() {
    // feature_group_count = 2: each output channel sees its own input channel.
    let lhs = f32_arr(&[1, 1, 2], vec![2.0, 3.0]);
    let rhs = f32_arr(&[1, 1, 2], vec![10.0, 100.0]);
    let output = lax::conv_general_dilated(
        &lhs,
        &rhs,
        "N0C",
        "0IO",
        "N0C",
        &[1],
        &[(0, 0)],
        &[1],
        &[1],
        2,
    )
    .unwrap();
    assert_eq!(shape_of(&output), vec![1, 1, 2]);
    assert_eq!(f32_data(&output), vec![20.0, 300.0]);

    // Stride 2 over a length-4 signal with kernel 2.
    let lhs = f32_arr(&[1, 4, 1], vec![1.0, 2.0, 3.0, 4.0]);
    let rhs = f32_arr(&[2, 1, 1], vec![1.0, 1.0]);
    let output = lax::conv_general_dilated(
        &lhs,
        &rhs,
        "N0C",
        "0IO",
        "N0C",
        &[2],
        &[(0, 0)],
        &[1],
        &[1],
        1,
    )
    .unwrap();
    assert_eq!(f32_data(&output), vec![3.0, 7.0]);

    // Invalid group counts are rejected.
    assert!(
        lax::conv_general_dilated(
            &lhs,
            &rhs,
            "N0C",
            "0IO",
            "N0C",
            &[1],
            &[(0, 0)],
            &[1],
            &[1],
            3
        )
        .is_err()
    );
}
