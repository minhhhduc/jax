use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::lax::{GatherDimensionNumbers, GatherScatterMode, gather};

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

fn i32_index(shape: &[usize], data: Vec<i32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_i32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn rows(operand: &CoreIrValue, indices: &CoreIrValue, mode: GatherScatterMode) -> CoreIrValue {
    gather(
        operand,
        indices,
        GatherDimensionNumbers {
            offset_dims: vec![1],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
        },
        &[1, 4],
        mode,
    )
    .unwrap()
}

#[test]
fn gather_selects_rows_and_scalars() {
    let operand: CoreIrValue = Arc::new(
        NdArrayValue::from_vec_f32(vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
        ])
        .reshape(&[3, 4])
        .unwrap(),
    );
    let indices = i32_index(&[2, 1], vec![2, 0]);
    let gathered = rows(&operand, &indices, GatherScatterMode::PromiseInBounds);
    assert_eq!(host(&gathered).shape(), &[2, 4]);
    assert_eq!(
        f32_data(&gathered),
        vec![8.0, 9.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0]
    );

    // Scalar extraction along a 1-D operand.
    let vector: CoreIrValue = Arc::new(NdArrayValue::from_vec_f32(vec![10.0, 20.0, 30.0]));
    let indices = i32_index(&[2, 1], vec![1, 2]);
    let gathered = gather(
        &vector,
        &indices,
        GatherDimensionNumbers {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
        },
        &[1],
        GatherScatterMode::PromiseInBounds,
    )
    .unwrap();
    assert_eq!(host(&gathered).shape(), &[2]);
    assert_eq!(f32_data(&gathered), vec![20.0, 30.0]);

    // `take`-style gather along axis 0 with two leading index dims; the
    // offset dim occupies output position 2.
    let indices = i32_index(&[2, 2, 1], vec![0, 2, 1, 1]);
    let gathered = gather(
        &operand,
        &indices,
        GatherDimensionNumbers {
            offset_dims: vec![2],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
        },
        &[1, 4],
        GatherScatterMode::PromiseInBounds,
    )
    .unwrap();
    assert_eq!(host(&gathered).shape(), &[2, 2, 4]);
    assert_eq!(
        f32_data(&gathered),
        vec![
            0.0, 1.0, 2.0, 3.0, //
            8.0, 9.0, 10.0, 11.0, //
            4.0, 5.0, 6.0, 7.0, //
            4.0, 5.0, 6.0, 7.0,
        ]
    );
}

#[test]
fn gather_modes_clip_fill_and_bounds() {
    let vector: CoreIrValue = Arc::new(NdArrayValue::from_vec_f32(vec![10.0, 20.0, 30.0]));
    let numbers = GatherDimensionNumbers {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        operand_batching_dims: vec![],
        start_indices_batching_dims: vec![],
    };
    let out_of_range = i32_index(&[1, 1], vec![5]);

    // clip clamps to the last valid start index.
    let clipped = gather(
        &vector,
        &out_of_range,
        numbers.clone(),
        &[1],
        GatherScatterMode::Clip,
    )
    .unwrap();
    assert_eq!(f32_data(&clipped), vec![30.0]);

    // fill uses the (default zero) fill value for out-of-bounds indices.
    let filled = gather(
        &vector,
        &out_of_range,
        numbers.clone(),
        &[1],
        GatherScatterMode::Fill,
    )
    .unwrap();
    assert_eq!(f32_data(&filled), vec![0.0]);

    // negative indices are also out of bounds.
    let negative = i32_index(&[1, 1], vec![-1]);
    let clipped = gather(
        &vector,
        &negative,
        numbers.clone(),
        &[1],
        GatherScatterMode::Clip,
    )
    .unwrap();
    assert_eq!(f32_data(&clipped), vec![10.0]);
    // Source `jax/_src/lax/slicing.py:297-302`: `PROMISE_IN_BOUNDS` performs
    // no bounds checking; on XLA, out-of-bounds gathers clamp.
    let promised = gather(
        &vector,
        &negative,
        numbers.clone(),
        &[1],
        GatherScatterMode::PromiseInBounds,
    )
    .unwrap();
    assert_eq!(f32_data(&promised), vec![10.0]);

    // Slice sizes must match the operand rank.
    assert!(
        gather(
            &vector,
            &i32_index(&[1, 1], vec![0]),
            numbers.clone(),
            &[1, 1],
            GatherScatterMode::PromiseInBounds
        )
        .is_err()
    );

    // Unsupported batching dims are reported explicitly.
    let batched = GatherDimensionNumbers {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        operand_batching_dims: vec![0],
        start_indices_batching_dims: vec![0],
    };
    assert!(
        gather(
            &vector,
            &i32_index(&[1, 1], vec![0]),
            batched,
            &[1],
            GatherScatterMode::PromiseInBounds
        )
        .is_err()
    );
}
