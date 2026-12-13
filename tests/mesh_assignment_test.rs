use ndarray::{Array1, Array2};
use num_bigint::BigInt;
use std::sync::Arc;

use jax::_src::core::SourceErrorClass;
use jax::_src::mesh_utils::{
    _generate_logical_mesh, _prefer_first_logical_axis_assignment, DeviceGrid,
};

fn assignment(rows: usize, columns: usize, values: &[i64]) -> Array2<i64> {
    Array2::from_shape_vec((rows, columns), values.to_vec()).unwrap()
}

#[test]
fn preference_matches_all_three_source_criteria_and_lexical_tie() {
    let empty_assignment = assignment(3, 1, &[1, 1, 1]);
    assert!(
        _prefer_first_logical_axis_assignment(
            &Array1::from(vec![1, 2, 1]),
            &Array1::from(vec![1, 1, 2]),
            &[2, 2, 4],
            &empty_assignment,
        )
        .unwrap()
    );

    assert!(
        _prefer_first_logical_axis_assignment(
            &Array1::from(vec![4, 4, 1]),
            &Array1::from(vec![1, 1, 16]),
            &[4, 4, 16],
            &empty_assignment,
        )
        .unwrap()
    );

    let assigned = assignment(2, 1, &[1, 2]);
    assert!(
        _prefer_first_logical_axis_assignment(
            &Array1::from(vec![2, 1]),
            &Array1::from(vec![1, 2]),
            &[2, 4],
            &assigned,
        )
        .unwrap()
    );

    let assigned = assignment(2, 1, &[2, 1]);
    assert!(
        _prefer_first_logical_axis_assignment(
            &Array1::from(vec![4, 2]),
            &Array1::from(vec![2, 4]),
            &[8, 8],
            &assigned,
        )
        .unwrap()
    );

    let overflow_assignment = assignment(2, 1, &[2, 2]);
    assert!(
        _prefer_first_logical_axis_assignment(
            &Array1::from(vec![i64::MAX, 3]),
            &Array1::from(vec![i64::MAX, 2]),
            &[1, 1],
            &overflow_assignment,
        )
        .unwrap()
    );

    assert!(
        _prefer_first_logical_axis_assignment(
            &Array1::from(vec![1, 2]),
            &Array1::from(vec![1, 1]),
            &[1, 1],
            &empty_assignment.slice(ndarray::s![..2, ..]).to_owned(),
        )
        .unwrap()
    );
}

#[test]
fn generated_mesh_preserves_source_axis_sort_and_device_identity() {
    let physical = DeviceGrid::from_vec((0_i32..384).map(Arc::new).collect(), &[12, 4, 8]).unwrap();
    let map = assignment(3, 3, &[2, 2, 3, 1, 2, 4, 1, 2, 2]);
    let logical = _generate_logical_mesh(&physical, &[2_usize, 8, 24], &map).unwrap();

    assert_eq!(logical.shape(), &[2, 8, 24]);
    let physical_values = physical.to_vec().unwrap();
    let logical_values = logical.to_vec().unwrap();
    assert!(physical_values.iter().all(|value| {
        logical_values
            .iter()
            .any(|candidate| Arc::ptr_eq(value, candidate))
    }));

    let inverse_shape = map
        .t()
        .iter()
        .copied()
        .map(BigInt::from)
        .collect::<Vec<_>>();
    let inverse = logical.reshape(&inverse_shape).unwrap();
    let transpose = (0..map.len())
        .map(|index| index % map.nrows() * map.ncols() + index / map.nrows())
        .collect::<Vec<_>>();
    let inverse = inverse
        .transpose(&transpose)
        .unwrap()
        .reshape(&[384_usize])
        .unwrap();
    assert_eq!(logical_values.len(), physical.len());
    let inverse_values = inverse.to_vec().unwrap();
    assert_eq!(inverse_values.len(), physical.len());
    for (actual, expected) in inverse_values.iter().zip(physical_values.iter()) {
        assert!(Arc::ptr_eq(actual, expected));
    }
}

#[test]
fn generated_mesh_rejects_empty_zip_after_physical_reshape() {
    let physical = DeviceGrid::from_vec(vec![7_i32], &[]).unwrap();
    let empty = Array2::<i64>::zeros((0, 0));
    let error = _generate_logical_mesh(&physical, &[] as &[usize], &empty).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "not enough values to unpack (expected 3, got 0)"
    );
}

#[test]
fn generated_mesh_preserves_shape_conversion_errors() {
    let physical = DeviceGrid::from_vec((0_i32..4).collect(), &[2, 2]).unwrap();
    let invalid = assignment(2, 2, &[-1, -1, 1, 1]);
    let error = _generate_logical_mesh(&physical, &[2_usize, 2], &invalid).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
}

#[test]
fn helper_macros_forward_each_expression_once() {
    let mut calls = 0;
    let root = jax::_prefer_first_logical_axis_assignment!(
        {
            calls += 1;
            Array1::from(vec![1_i64, 2])
        },
        {
            calls += 1;
            Array1::from(vec![1_i64, 1])
        },
        {
            calls += 1;
            vec![1_usize, 1]
        },
        {
            calls += 1;
            assignment(2, 1, &[1, 1])
        },
    )
    .unwrap();
    assert!(root);
    assert_eq!(calls, 4);

    let physical = DeviceGrid::from_vec(vec![0_i32, 1], &[2]).unwrap();
    let generated = jax::macros::_src::mesh_utils::_generate_logical_mesh!(
        {
            calls += 1;
            physical.clone()
        },
        {
            calls += 1;
            vec![2_usize]
        },
        {
            calls += 1;
            assignment(1, 1, &[2])
        },
    )
    .unwrap();
    assert_eq!(calls, 7);
    assert_eq!(generated.to_vec().unwrap(), vec![0, 1]);
}

#[test]
fn bigint_shape_input_is_read_only_and_error_taxonomy_is_source_shaped() {
    let physical = DeviceGrid::from_vec(vec![0_i32, 1], &[2]).unwrap();
    let shape = vec![BigInt::from(2_u8)];
    let map = assignment(1, 1, &[2]);
    let generated = _generate_logical_mesh(&physical, &shape, &map).unwrap();
    assert_eq!(generated.to_vec().unwrap(), vec![0, 1]);
}
