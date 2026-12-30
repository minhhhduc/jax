use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::lax::{
    GatherScatterMode, ScatterDimensionNumbers, scatter, scatter_add, scatter_mul,
};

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

fn f32_arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

#[test]
fn scatter_update_add_and_mul() {
    let operand = f32_arr(&[3, 2], vec![0.0; 6]);
    let indices = i32_index(&[2, 1], vec![1, 2]);
    let updates = f32_arr(&[2, 2], vec![10.0, 11.0, 20.0, 21.0]);
    let numbers = ScatterDimensionNumbers {
        update_window_dims: vec![1],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        operand_batching_dims: vec![],
        scatter_indices_batching_dims: vec![],
    };
    let scattered = scatter(
        &operand,
        &indices,
        &updates,
        &numbers,
        GatherScatterMode::PromiseInBounds,
    )
    .unwrap();
    assert_eq!(f32_data(&scattered), vec![0.0, 0.0, 10.0, 11.0, 20.0, 21.0]);

    // Duplicate indices: updates combine in order.
    let operand = f32_arr(&[3], vec![1.0, 2.0, 3.0]);
    let indices = i32_index(&[2, 1], vec![1, 1]);
    let updates = f32_arr(&[2], vec![5.0, 7.0]);
    let scalar = ScatterDimensionNumbers {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        operand_batching_dims: vec![],
        scatter_indices_batching_dims: vec![],
    };
    let added = scatter_add(
        &operand,
        &indices,
        &updates,
        &scalar,
        GatherScatterMode::PromiseInBounds,
    )
    .unwrap();
    assert_eq!(f32_data(&added), vec![1.0, 14.0, 3.0]);
    let multiplied = scatter_mul(
        &operand,
        &indices,
        &updates,
        &scalar,
        GatherScatterMode::PromiseInBounds,
    )
    .unwrap();
    assert_eq!(f32_data(&multiplied), vec![1.0, 70.0, 3.0]);
}

#[test]
fn scatter_modes_clip_and_drop() {
    let operand = f32_arr(&[3], vec![0.0; 3]);
    let numbers = ScatterDimensionNumbers {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        operand_batching_dims: vec![],
        scatter_indices_batching_dims: vec![],
    };
    let indices = i32_index(&[2, 1], vec![9, -1]);
    let updates = f32_arr(&[2], vec![5.0, 7.0]);

    // clip clamps both indices; the later update wins on the same slot.
    let clipped = scatter(
        &operand,
        &indices,
        &updates,
        &numbers,
        GatherScatterMode::Clip,
    )
    .unwrap();
    assert_eq!(f32_data(&clipped), vec![7.0, 0.0, 5.0]);
    let updated_last = scatter(
        &operand,
        &i32_index(&[1, 1], vec![9]),
        &f32_arr(&[1], vec![5.0]),
        &numbers,
        GatherScatterMode::Clip,
    )
    .unwrap();
    assert_eq!(f32_data(&updated_last), vec![0.0, 0.0, 5.0]);

    // fill and drop leave out-of-bounds updates unapplied.
    for mode in [GatherScatterMode::Fill, GatherScatterMode::Drop] {
        let result = scatter(&operand, &indices, &updates, &numbers, mode).unwrap();
        assert_eq!(f32_data(&result), vec![0.0, 0.0, 0.0]);
    }

    // Source `jax/_src/lax/slicing.py:297-302`: `PROMISE_IN_BOUNDS` performs
    // no bounds checking; on XLA, out-of-bounds scatters are discarded.
    let promised = scatter(
        &operand,
        &indices,
        &updates,
        &numbers,
        GatherScatterMode::PromiseInBounds,
    )
    .unwrap();
    assert_eq!(f32_data(&promised), vec![0.0, 0.0, 0.0]);
}
