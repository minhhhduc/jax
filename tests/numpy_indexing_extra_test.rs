use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::numpy;

fn arr(shape: &[usize], data: Vec<i32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_i32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<i32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
        .shape()
        .to_vec()
}

#[test]
fn nonzero_argwhere_diff_roll_and_flip() {
    // nonzero over a 2-D mask.
    let mask = arr(&[2, 3], vec![0, 1, 0, 1, 0, 1]);
    let indices = numpy::nonzero(&mask, None, None).unwrap();
    assert_eq!(indices.len(), 2);
    assert_eq!(data(&indices[0]), vec![0, 1, 1]);
    assert_eq!(data(&indices[1]), vec![1, 0, 2]);

    // size/fill_value pad the index arrays.
    let padded = numpy::nonzero(&mask, Some(4), Some(-1)).unwrap();
    assert_eq!(data(&padded[0]), vec![0, 1, 1, -1]);
    assert_eq!(data(&padded[1]), vec![1, 0, 2, -1]);

    // argwhere stacks the coordinates as rows.
    let stacked = numpy::argwhere(&mask).unwrap();
    assert_eq!(shape_of(&stacked), vec![3, 2]);
    assert_eq!(data(&stacked), vec![0, 1, 1, 0, 1, 2]);

    // diff with n = 1 and n = 2, both axes, plus prepend.
    let values = arr(&[5], vec![1, 3, 6, 10, 15]);
    assert_eq!(
        data(&numpy::diff(&values, 1, -1, None, None).unwrap()),
        vec![2, 3, 4, 5]
    );
    assert_eq!(
        data(&numpy::diff(&values, 2, -1, None, None).unwrap()),
        vec![1, 1, 1]
    );
    let grid = arr(&[2, 2], vec![1, 2, 4, 8]);
    assert_eq!(
        data(&numpy::diff(&grid, 1, 0, None, None).unwrap()),
        vec![3, 6]
    );
    let prepended = arr(&[1], vec![0]);
    assert_eq!(
        data(&numpy::diff(&values, 1, -1, Some(&prepended), None).unwrap()),
        vec![1, 2, 3, 4, 5]
    );

    // roll wraps around; flip reverses.
    let vector = arr(&[5], vec![1, 2, 3, 4, 5]);
    assert_eq!(
        data(&numpy::roll(&vector, &[2], None).unwrap()),
        vec![4, 5, 1, 2, 3]
    );
    assert_eq!(
        data(&numpy::roll(&vector, &[-1], None).unwrap()),
        vec![2, 3, 4, 5, 1]
    );
    let grid = arr(&[2, 2], vec![1, 2, 3, 4]);
    assert_eq!(
        data(&numpy::roll(&grid, &[1], Some(&[0])).unwrap()),
        vec![3, 4, 1, 2]
    );
    assert_eq!(
        data(&numpy::flip(&grid, Some(&[1])).unwrap()),
        vec![2, 1, 4, 3]
    );
    assert_eq!(data(&numpy::flip(&grid, None).unwrap()), vec![4, 3, 2, 1]);
}
