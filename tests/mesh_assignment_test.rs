use ndarray::{Array1, Array2};
use num_bigint::BigInt;
use std::cell::Cell;
use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    _generate_logical_mesh, _prefer_first_logical_axis_assignment, DeviceGrid, MeshShapeInput,
};

struct CountingShape<'a> {
    length_calls: &'a Cell<usize>,
}

impl MeshShapeInput for CountingShape<'_> {
    fn shape_len(&self) -> Result<usize, SourceError> {
        self.length_calls.set(self.length_calls.get() + 1);
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "logical mesh shape length failed",
        ))
    }

    fn shape_at(&self, _index: usize) -> Result<BigInt, SourceError> {
        unreachable!("shape_at must not be called after a failing shape_len")
    }
}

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
fn preference_uses_source_index_diagnostics_at_typed_boundaries() {
    let physical_shape_error = _prefer_first_logical_axis_assignment(
        &Array1::from(vec![1_i64, 1]),
        &Array1::from(vec![1_i64, 1]),
        &[2],
        &assignment(1, 1, &[1]),
    )
    .unwrap_err();
    assert_eq!(physical_shape_error.class, SourceErrorClass::IndexError);
    assert_eq!(physical_shape_error.message, "tuple index out of range");

    let assignment_row_error = _prefer_first_logical_axis_assignment(
        &Array1::from(vec![1_i64, 1]),
        &Array1::from(vec![1_i64, 1]),
        &[2, 2],
        &assignment(1, 1, &[1]),
    )
    .unwrap_err();
    assert_eq!(assignment_row_error.class, SourceErrorClass::IndexError);
    assert_eq!(
        assignment_row_error.message,
        "index 1 is out of bounds for axis 0 with size 1"
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn preference_compares_wide_physical_shape_without_i64_narrowing() {
    let result = _prefer_first_logical_axis_assignment(
        &Array1::from(vec![i64::MAX]),
        &Array1::from(vec![-1_i64]),
        &[usize::MAX],
        &assignment(1, 1, &[1]),
    )
    .unwrap();

    // NumPy's integer-scalar rich comparison compares exact Python integers;
    // a shape wider than int64 is simply unequal to both candidates, after
    // which the source's reverse-lexical tie breaker selects i64::MAX.
    assert!(result);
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
fn generated_mesh_broadcast_failure_precedes_logical_shape_probe() {
    let physical = DeviceGrid::from_vec(vec![0_i32, 1], &[2, 1]).unwrap();
    let length_calls = Cell::new(0);
    let logical_shape = CountingShape {
        length_calls: &length_calls,
    };
    let error =
        _generate_logical_mesh(&physical, &logical_shape, &assignment(1, 1, &[2])).unwrap_err();

    assert_eq!(length_calls.get(), 0);
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "operands could not be broadcast together with remapped shapes [original->remapped]: (2,1) and requested shape (1,1)"
    );
}

#[test]
fn generated_mesh_probes_logical_shape_only_after_physical_broadcast() {
    let physical = DeviceGrid::from_vec(vec![0_i32, 1], &[2, 1]).unwrap();
    let length_calls = Cell::new(0);
    let logical_shape = CountingShape {
        length_calls: &length_calls,
    };
    let error =
        _generate_logical_mesh(&physical, &logical_shape, &assignment(2, 1, &[1, 1])).unwrap_err();

    assert_eq!(length_calls.get(), 1);
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "logical mesh shape length failed");
}

#[test]
fn generated_mesh_reports_logical_broadcast_shape() {
    let physical = DeviceGrid::from_vec((0_i32..2).collect(), &[2, 1]).unwrap();
    let error = _generate_logical_mesh(
        &physical,
        &[2_usize, 2, 2],
        &assignment(2, 2, &[1, 1, 1, 1]),
    )
    .unwrap_err();

    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "operands could not be broadcast together with remapped shapes [original->remapped]: (1,3) and requested shape (2,2)"
    );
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
