//! Eager `jax.numpy` elementwise and shape operations over host arrays.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::NdArrayValue;
use jax::numpy::lax_numpy as jnp;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    match host(value).storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    }
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    match host(value).storage() {
        jax::_src::ndarray_host::NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn reduction_axis_contract_rejects_duplicates_and_out_of_range() {
    use jax::_src::numpy::reductions;

    let matrix = arr(&[2, 3], vec![1.0; 6]);
    assert!(reductions::sum(&matrix, Some(&[0, -2]), false).is_err());
    assert!(reductions::var(&matrix, Some(&[0, 3]), 0.0, false).is_err());
    assert_eq!(
        f32_data(&reductions::sum(&matrix, Some(&[-1]), false).unwrap()),
        vec![3.0, 3.0]
    );
}

#[test]
fn tensor_contraction_contract_validates_axes_and_dimensions() {
    use jax::_src::numpy::tensor_contractions::{
        validate_matmul_shapes, validate_tensordot_axes,
    };

    validate_tensordot_axes(&[2, 3], &[3, 4], &[1], &[0]).unwrap();
    assert!(validate_tensordot_axes(&[2, 3], &[4, 2], &[1], &[0]).is_err());
    assert!(validate_tensordot_axes(&[2, 3], &[3, 4], &[2], &[0]).is_err());
    assert!(validate_tensordot_axes(&[2, 2], &[2, 2], &[0, 0], &[0, 1]).is_err());
    validate_matmul_shapes(&[2, 3], &[3, 4]).unwrap();
    assert!(validate_matmul_shapes(&[2, 3], &[4, 2]).is_err());
}

fn close_i32(actual: &[i32], expected: &[i32]) {
    assert_eq!(actual, expected);
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!((a - e).abs() < 1e-6, "{actual:?} != {expected:?}");
    }
}

#[test]
fn elementwise_ufuncs_match_reference_values() {
    let x = arr(&[2], vec![1.0, -2.0]);
    let y = arr(&[2], vec![3.0, 4.0]);

    close(&f32_data(&jnp::add(&x, &y).unwrap()), &[4.0, 2.0]);
    close(&f32_data(&jnp::subtract(&x, &y).unwrap()), &[-2.0, -6.0]);
    close(&f32_data(&jnp::multiply(&x, &y).unwrap()), &[3.0, -8.0]);
    close(
        &f32_data(&jnp::true_divide(&x, &y).unwrap()),
        &[1.0 / 3.0, -0.5],
    );
    close(&f32_data(&jnp::maximum(&x, &y).unwrap()), &[3.0, 4.0]);
    close(&f32_data(&jnp::minimum(&x, &y).unwrap()), &[1.0, -2.0]);
    close(&f32_data(&jnp::negative(&x).unwrap()), &[-1.0, 2.0]);
    close(&f32_data(&jnp::abs(&x).unwrap()), &[1.0, 2.0]);
    close(&f32_data(&jnp::square(&x).unwrap()), &[1.0, 4.0]);
    close(&f32_data(&jnp::positive(&x).unwrap()), &f32_data(&x));
    close(
        &f32_data(&jnp::sin(&x).unwrap()),
        &[1.0_f32.sin(), (-2.0_f32).sin()],
    );
    close(
        &f32_data(&jnp::log(&y).unwrap()),
        &[3.0_f32.ln(), 4.0_f32.ln()],
    );
    close(&f32_data(&jnp::sqrt(&y).unwrap()), &[3.0_f32.sqrt(), 2.0]);
    close(&f32_data(&jnp::floor(&y).unwrap()), &[3.0, 4.0]);
}

#[test]
fn comparisons_and_logical_ops_return_bool_arrays() {
    let x = arr(&[3], vec![1.0, 2.0, 3.0]);
    let y = arr(&[3], vec![2.0, 2.0, 1.0]);

    let mask = |value: CoreIrValue| match host(&value).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => values.clone(),
        other => panic!("expected bool storage, got {other:?}"),
    };
    assert_eq!(mask(jnp::equal(&x, &y).unwrap()), vec![false, true, false]);
    assert_eq!(
        mask(jnp::not_equal(&x, &y).unwrap()),
        vec![true, false, true]
    );
    assert_eq!(mask(jnp::less(&x, &y).unwrap()), vec![true, false, false]);
    assert_eq!(
        mask(jnp::less_equal(&x, &y).unwrap()),
        vec![true, true, false]
    );
    assert_eq!(
        mask(jnp::greater(&x, &y).unwrap()),
        vec![false, false, true]
    );
    assert_eq!(
        mask(jnp::greater_equal(&x, &y).unwrap()),
        vec![false, true, true]
    );

    let left = jnp::greater(&x, &y).unwrap();
    assert_eq!(
        mask(jnp::logical_not(&left).unwrap()),
        vec![true, true, false]
    );
    let right = jnp::less(&x, &y).unwrap();
    assert_eq!(
        mask(jnp::logical_or(&left, &right).unwrap()),
        vec![true, false, true]
    );
    assert_eq!(
        mask(jnp::logical_and(&left, &right).unwrap()),
        vec![false, false, false]
    );
}

#[test]
fn shape_operations_preserve_data_layout() {
    let x = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let reshaped = jnp::reshape(&x, &[4]).unwrap();
    assert_eq!(host(&reshaped).shape(), &[4]);
    assert_eq!(f32_data(&reshaped), vec![1.0, 2.0, 3.0, 4.0]);

    let inferred = jnp::reshape(&x, &[-1]).unwrap();
    assert_eq!(host(&inferred).shape(), &[4]);
    let err = jnp::reshape(&x, &[-1, -1]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));

    let transposed = jnp::transpose(&x, None).unwrap();
    assert_eq!(host(&transposed).shape(), &[2, 2]);
    assert_eq!(f32_data(&transposed), vec![1.0, 3.0, 2.0, 4.0]);

    let squeezed = jnp::squeeze(&arr(&[1, 3, 1], vec![1.0, 2.0, 3.0]), None).unwrap();
    assert_eq!(host(&squeezed).shape(), &[3]);

    let expanded = jnp::expand_dims(&arr(&[3], vec![1.0, 2.0, 3.0]), 1).unwrap();
    assert_eq!(host(&expanded).shape(), &[3, 1]);

    let broadcast = jnp::broadcast_to(&arr(&[], vec![2.5]), &[2, 2]).unwrap();
    assert_eq!(host(&broadcast).shape(), &[2, 2]);
    close(&f32_data(&broadcast), &[2.5, 2.5, 2.5, 2.5]);

    let concatenated = jnp::concatenate(&[x.clone(), x.clone()], 0).unwrap();
    assert_eq!(host(&concatenated).shape(), &[4, 2]);
    assert_eq!(
        f32_data(&concatenated),
        vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    );

    let stacked = jnp::stack(&[arr(&[2], vec![1.0, 2.0]), arr(&[2], vec![3.0, 4.0])], 0).unwrap();
    assert_eq!(host(&stacked).shape(), &[2, 2]);
    assert_eq!(f32_data(&stacked), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn astype_and_shape_errors_match_source_diagnostics() {
    let x = arr(&[2], vec![1.5, -2.5]);
    let as_f64 = jnp::astype(&x, DType::Float64).unwrap();
    assert_eq!(host(&as_f64).dtype(), DType::Float64);

    let err = jnp::broadcast_to(&arr(&[3], vec![1.0, 2.0, 3.0]), &[2, 2]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));

    let err = jnp::transpose(&x, Some(&[0, 1])).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));

    let err = jnp::concatenate(&[], 0).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn reductions_match_host_kernel_values() {
    let x = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);

    let total = jnp::sum(&x, None, false).unwrap();
    close(&f32_data(&total), &[10.0]);

    let column_sums = jnp::sum(&x, Some(&[0]), false).unwrap();
    assert_eq!(host(&column_sums).shape(), &[2]);
    close(&f32_data(&column_sums), &[4.0, 6.0]);

    let row_sums = jnp::sum(&x, Some(&[1]), true).unwrap();
    assert_eq!(host(&row_sums).shape(), &[2, 1]);
    close(&f32_data(&row_sums), &[3.0, 7.0]);

    close(&f32_data(&jnp::prod(&x, None, false).unwrap()), &[24.0]);
    close(&f32_data(&jnp::mean(&x, None, false).unwrap()), &[2.5]);
    close(&f32_data(&jnp::max(&x, None, false).unwrap()), &[4.0]);
    close(&f32_data(&jnp::min(&x, None, false).unwrap()), &[1.0]);

    let mask = jnp::greater(&x, &arr(&[2, 2], vec![2.0, 2.0, 2.0, 2.0])).unwrap();
    match host(&jnp::any(&mask, None, false).unwrap()).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => assert_eq!(values, &vec![true]),
        other => panic!("expected bool storage, got {other:?}"),
    }
    match host(&jnp::all(&mask, None, false).unwrap()).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => assert_eq!(values, &vec![false]),
        other => panic!("expected bool storage, got {other:?}"),
    }
}

#[test]
fn creation_helpers_fill_expected_buffers() {
    let zeros = jnp::zeros(&[2, 2], DType::Float32).unwrap();
    assert_eq!(host(&zeros).shape(), &[2, 2]);
    close(&f32_data(&zeros), &[0.0, 0.0, 0.0, 0.0]);

    let ones = jnp::ones(&[3], DType::Float32).unwrap();
    assert_eq!(host(&ones).shape(), &[3]);
    close(&f32_data(&ones), &[1.0, 1.0, 1.0]);

    let full = jnp::full(&[2], jax::_src::ndarray_host::NdArrayScalar::F32(2.5)).unwrap();
    close(&f32_data(&full), &[2.5, 2.5]);

    let literal = jnp::array(vec![1.0, 2.0, 3.0]);
    assert_eq!(host(&literal).shape(), &[3]);
    close(&f32_data(&literal), &[1.0, 2.0, 3.0]);

    let range = jnp::arange(0.0, 3.0, 1.0).unwrap();
    close(&f32_data(&range), &[0.0, 1.0, 2.0]);
    let descending = jnp::arange(2.0, -1.0, -1.0).unwrap();
    close(&f32_data(&descending), &[2.0, 1.0, 0.0]);

    let err = jnp::arange(0.0, 1.0, 0.0).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn array_creation_arange_rejects_non_finite_contract_inputs() {
    for args in [
        (f32::INFINITY, 1.0, 1.0),
        (0.0, f32::NEG_INFINITY, -1.0),
        (0.0, 1.0, f32::NAN),
    ] {
        let error = jnp::arange(args.0, args.1, args.2).unwrap_err();
        assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    }
}

#[test]
fn select_clip_and_isfinite_follow_lax_rules() {
    let condition = jnp::greater(&arr(&[2], vec![1.0, 3.0]), &arr(&[2], vec![2.0, 2.0])).unwrap();
    let selected = jnp::where_(
        &condition,
        &arr(&[2], vec![1.0, 2.0]),
        &arr(&[2], vec![3.0, 4.0]),
    )
    .unwrap();
    close(&f32_data(&selected), &[3.0, 2.0]);

    let clipped = jnp::clip(
        &arr(&[3], vec![-2.0, 0.5, 3.0]),
        Some(&arr(&[], vec![-1.0])),
        Some(&arr(&[], vec![1.0])),
    )
    .unwrap();
    close(&f32_data(&clipped), &[-1.0, 0.5, 1.0]);

    let finite = jnp::isfinite(&arr(&[3], vec![1.0, f32::INFINITY, f32::NAN])).unwrap();
    match host(&finite).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => {
            assert_eq!(values, &vec![true, false, false])
        }
        other => panic!("expected bool storage, got {other:?}"),
    }
}

#[test]
fn dot_and_matmul_contract_one_and_two_dimension_operands() {
    let matrix = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let other = arr(&[2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    let vector = arr(&[2], vec![1.0, 2.0]);

    let product = jnp::matmul(&matrix, &other).unwrap();
    assert_eq!(host(&product).shape(), &[2, 2]);
    close(&f32_data(&product), &[19.0, 22.0, 43.0, 50.0]);

    let matrix_vector = jnp::dot(&matrix, &vector).unwrap();
    assert_eq!(host(&matrix_vector).shape(), &[2]);
    close(&f32_data(&matrix_vector), &[5.0, 11.0]);

    let vector_matrix = jnp::dot(&vector, &matrix).unwrap();
    assert_eq!(host(&vector_matrix).shape(), &[2]);
    close(&f32_data(&vector_matrix), &[7.0, 10.0]);

    let inner = jnp::dot(&vector, &vector).unwrap();
    assert_eq!(host(&inner).shape(), &[] as &[usize]);
    close(&f32_data(&inner), &[5.0]);

    let batched = jnp::matmul(
        &arr(&[1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        &arr(&[1, 2, 2], vec![1.0, 0.0, 0.0, 1.0]),
    )
    .unwrap();
    assert_eq!(host(&batched).shape(), &[1, 2, 2]);
    close(&f32_data(&batched), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn pad_and_eye_follow_constant_mode_rules() {
    let padded = jnp::pad(&arr(&[2], vec![1.0, 2.0]), &[(1, 0)], &arr(&[], vec![9.0])).unwrap();
    assert_eq!(host(&padded).shape(), &[3]);
    close(&f32_data(&padded), &[9.0, 1.0, 2.0]);

    let padded_2d = jnp::pad(
        &arr(&[1, 1], vec![5.0]),
        &[(1, 1), (1, 1)],
        &arr(&[], vec![0.0]),
    )
    .unwrap();
    assert_eq!(host(&padded_2d).shape(), &[3, 3]);
    close(
        &f32_data(&padded_2d),
        &[0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
    );

    let identity = jnp::eye(3, DType::Float32).unwrap();
    assert_eq!(host(&identity).shape(), &[3, 3]);
    close(
        &f32_data(&identity),
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );

    let err = jnp::pad(
        &arr(&[2], vec![1.0, 2.0]),
        &[(1, 0), (1, 0)],
        &arr(&[], vec![0.0]),
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn take_ravel_and_axis_moves_preserve_values() {
    let vector = arr(&[3], vec![10.0, 20.0, 30.0]);
    close(
        &f32_data(&jnp::take(&vector, &[2, 0], Some(0)).unwrap()),
        &[30.0, 10.0],
    );
    close(
        &f32_data(&jnp::take(&vector, &[-1], Some(0)).unwrap()),
        &[30.0],
    );
    close(
        &f32_data(&jnp::ravel(&arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])).unwrap()),
        &[1.0, 2.0, 3.0, 4.0],
    );

    let matrix = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let columns = jnp::take(&matrix, &[1], Some(1)).unwrap();
    assert_eq!(host(&columns).shape(), &[2, 1]);
    close(&f32_data(&columns), &[2.0, 4.0]);

    let flattened_take = jnp::take(&matrix, &[3, 1], None).unwrap();
    close(&f32_data(&flattened_take), &[4.0, 2.0]);

    let swapped = jnp::swapaxes(&matrix, 0, 1).unwrap();
    assert_eq!(f32_data(&swapped), vec![1.0, 3.0, 2.0, 4.0]);

    let cube = arr(&[2, 1, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let moved = jnp::moveaxis(&cube, 0, 2).unwrap();
    assert_eq!(host(&moved).shape(), &[1, 2, 2]);
    assert_eq!(f32_data(&moved), vec![1.0, 3.0, 2.0, 4.0]);

    let oob = f32_data(&jnp::take(&vector, &[5], Some(0)).unwrap());
    assert_eq!(oob.len(), 1);
    assert!(oob[0].is_nan());
}

#[test]
fn repeat_and_tile_interleave_values_like_numpy() {
    let vector = arr(&[2], vec![1.0, 2.0]);
    close(
        &f32_data(&jnp::repeat(&vector, 2, Some(0)).unwrap()),
        &[1.0, 1.0, 2.0, 2.0],
    );

    let matrix = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let repeated = jnp::repeat(&matrix, 2, Some(1)).unwrap();
    assert_eq!(host(&repeated).shape(), &[2, 4]);
    close(
        &f32_data(&repeated),
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
    );

    let flattened = jnp::repeat(&matrix, 2, None).unwrap();
    assert_eq!(host(&flattened).shape(), &[8]);
    close(
        &f32_data(&flattened),
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
    );

    let tiled = jnp::tile(&vector, &[2]).unwrap();
    close(&f32_data(&tiled), &[1.0, 2.0, 1.0, 2.0]);

    let tiled_rank2 = jnp::tile(&vector, &[2, 2]).unwrap();
    assert_eq!(host(&tiled_rank2).shape(), &[2, 4]);
    close(
        &f32_data(&tiled_rank2),
        &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
    );

    let tiled_rows = jnp::tile(&matrix, &[2, 1]).unwrap();
    assert_eq!(host(&tiled_rows).shape(), &[4, 2]);
    close(
        &f32_data(&tiled_rows),
        &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
    );

    let empty_rep = jnp::repeat(&vector, 0, Some(0)).unwrap();
    assert_eq!(host(&empty_rep).shape(), &[0]);
}

#[test]
fn argmax_and_argmin_reduce_with_numpy_tie_and_nan_rules() {
    let vector = arr(&[4], vec![1.0, 3.0, 3.0, 2.0]);
    close_i32(
        &i32_data(&jnp::argmax(&vector, None, DType::Int32).unwrap()),
        &[1],
    );
    close_i32(
        &i32_data(&jnp::argmin(&vector, None, DType::Int32).unwrap()),
        &[0],
    );

    let matrix = arr(&[2, 3], vec![1.0, 5.0, 2.0, 7.0, 4.0, 6.0]);
    close_i32(
        &i32_data(&jnp::argmax(&matrix, Some(0), DType::Int32).unwrap()),
        &[1, 0, 1],
    );
    close_i32(
        &i32_data(&jnp::argmax(&matrix, Some(1), DType::Int32).unwrap()),
        &[1, 0],
    );
    close_i32(
        &i32_data(&jnp::argmin(&matrix, Some(1), DType::Int32).unwrap()),
        &[0, 1],
    );

    // NaNs win both reductions, and ties keep the first index.
    let with_nan = arr(&[3], vec![1.0, f32::NAN, 2.0]);
    close_i32(
        &i32_data(&jnp::argmax(&with_nan, Some(0), DType::Int32).unwrap()),
        &[1],
    );
    close_i32(
        &i32_data(&jnp::argmin(&with_nan, Some(0), DType::Int32).unwrap()),
        &[1],
    );

    let empty: CoreIrValue = Arc::new(NdArrayValue::from_vec_f32(Vec::new()));
    let err = jnp::argmax(&empty, Some(0), DType::Int32).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));

    let bad_axis = jnp::argmax(&vector, Some(4), DType::Int32).unwrap_err();
    assert_eq!(bad_axis.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn cumulative_sums_and_products_scan_each_axis() {
    let vector = arr(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    close(
        &f32_data(&jnp::cumsum(&vector, Some(0), None).unwrap()),
        &[1.0, 3.0, 6.0, 10.0],
    );
    close(
        &f32_data(&jnp::cumprod(&vector, Some(0), None).unwrap()),
        &[1.0, 2.0, 6.0, 24.0],
    );

    let matrix = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let along_columns = jnp::cumsum(&matrix, Some(0), None).unwrap();
    assert_eq!(host(&along_columns).shape(), &[2, 2]);
    close(&f32_data(&along_columns), &[1.0, 2.0, 4.0, 6.0]);

    let along_rows = jnp::cumsum(&matrix, Some(1), None).unwrap();
    close(&f32_data(&along_rows), &[1.0, 3.0, 3.0, 7.0]);

    let flattened = jnp::cumsum(&matrix, None, None).unwrap();
    close(&f32_data(&flattened), &[1.0, 3.0, 6.0, 10.0]);

    let as_f64 = jnp::cumsum(&vector, Some(0), Some(DType::Float64)).unwrap();
    assert_eq!(host(&as_f64).dtype(), DType::Float64);

    let err = jnp::cumsum(&vector, Some(2), None).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn atleast_and_stack_helpers_promote_shapes() {
    let scalar = arr(&[], vec![3.0]);
    assert_eq!(host(&jnp::atleast_1d(&scalar).unwrap()).shape(), &[1]);
    assert_eq!(host(&jnp::atleast_2d(&scalar).unwrap()).shape(), &[1, 1]);
    assert_eq!(host(&jnp::atleast_3d(&scalar).unwrap()).shape(), &[1, 1, 1]);

    let vector = arr(&[3], vec![1.0, 2.0, 3.0]);
    assert_eq!(host(&jnp::atleast_2d(&vector).unwrap()).shape(), &[1, 3]);
    assert_eq!(host(&jnp::atleast_3d(&vector).unwrap()).shape(), &[1, 3, 1]);

    let matrix = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(host(&jnp::atleast_3d(&matrix).unwrap()).shape(), &[2, 2, 1]);

    let h_vector = jnp::hstack(&[arr(&[2], vec![1.0, 2.0]), arr(&[2], vec![3.0, 4.0])]).unwrap();
    assert_eq!(host(&h_vector).shape(), &[4]);
    close(&f32_data(&h_vector), &[1.0, 2.0, 3.0, 4.0]);

    let h_matrix = jnp::hstack(&[matrix.clone(), matrix.clone()]).unwrap();
    assert_eq!(host(&h_matrix).shape(), &[2, 4]);

    let v_matrix = jnp::vstack(&[arr(&[2], vec![1.0, 2.0]), arr(&[2], vec![3.0, 4.0])]).unwrap();
    assert_eq!(host(&v_matrix).shape(), &[2, 2]);
    close(&f32_data(&v_matrix), &[1.0, 2.0, 3.0, 4.0]);

    let err = jnp::vstack(&[]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn numpy_namespace_reexports_the_array_api() {
    // `jax.numpy` mirrors `jax/numpy/__init__.py` re-exports.
    let x = arr(&[2], vec![1.0, 2.0]);
    let y = arr(&[2], vec![3.0, 4.0]);
    close(&f32_data(&jax::numpy::add(&x, &y).unwrap()), &[4.0, 6.0]);
    assert_eq!(
        host(&jax::numpy::reshape(&x, &[1, 2]).unwrap()).shape(),
        &[1, 2]
    );
    close(
        &f32_data(&jax::numpy::lax_numpy::sum(&y, None, false).unwrap()),
        &[7.0],
    );
}

#[test]
fn linspace_and_logspace_follow_endpoint_rules() {
    let values = jnp::linspace(0.0, 1.0, 5, true, DType::Float32).unwrap();
    assert_eq!(host(&values).shape(), &[5]);
    close(&f32_data(&values), &[0.0, 0.25, 0.5, 0.75, 1.0]);

    let without_endpoint = jnp::linspace(0.0, 1.0, 4, false, DType::Float32).unwrap();
    close(&f32_data(&without_endpoint), &[0.0, 0.25, 0.5, 0.75]);

    let single = jnp::linspace(2.0, 3.0, 1, true, DType::Float32).unwrap();
    close(&f32_data(&single), &[2.0]);

    let empty = jnp::linspace(0.0, 1.0, 0, true, DType::Float32).unwrap();
    assert_eq!(host(&empty).shape(), &[0]);
    assert_eq!(host(&empty).dtype(), DType::Float32);

    let as_f64 = jnp::linspace(0.0, 1.0, 2, true, DType::Float64).unwrap();
    assert_eq!(host(&as_f64).dtype(), DType::Float64);

    let logs = jnp::logspace(0.0, 2.0, 3, 10.0, true, DType::Float32).unwrap();
    close(&f32_data(&logs), &[1.0, 10.0, 100.0]);
}

#[test]
fn diagonal_and_triangle_helpers_match_numpy() {
    let matrix = arr(&[3, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    close(
        &f32_data(&jnp::triu(&matrix, 0).unwrap()),
        &[1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 0.0, 9.0],
    );
    close(
        &f32_data(&jnp::triu(&matrix, 1).unwrap()),
        &[0.0, 2.0, 3.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0],
    );
    close(
        &f32_data(&jnp::tril(&matrix, 0).unwrap()),
        &[1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0],
    );
    close(
        &f32_data(&jnp::tril(&matrix, -1).unwrap()),
        &[0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 7.0, 8.0, 0.0],
    );

    let vector = arr(&[3], vec![1.0, 2.0, 3.0]);
    close(
        &f32_data(&jnp::diag(&vector, 0).unwrap()),
        &[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0],
    );
    close(
        &f32_data(&jnp::diag(&vector, 1).unwrap()),
        &[
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0,
        ],
    );
    close(
        &f32_data(&jnp::diag(&vector, -1).unwrap()),
        &[
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0,
        ],
    );
    close(&f32_data(&jnp::diag(&matrix, 0).unwrap()), &[1.0, 5.0, 9.0]);
    close(&f32_data(&jnp::trace(&matrix).unwrap()), &[15.0]);
    close(&f32_data(&jnp::diag(&matrix, 1).unwrap()), &[2.0, 6.0]);
    close(&f32_data(&jnp::diag(&matrix, -1).unwrap()), &[4.0, 8.0]);
    close(&f32_data(&jnp::diag(&matrix, 2).unwrap()), &[3.0]);
    close(&f32_data(&jnp::diag(&matrix, 3).unwrap()), &[]);

    let outer = jnp::outer(&arr(&[2], vec![1.0, 2.0]), &arr(&[3], vec![3.0, 4.0, 5.0])).unwrap();
    assert_eq!(host(&outer).shape(), &[2, 3]);
    close(&f32_data(&outer), &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0]);
}

#[test]
fn isnan_and_isinf_use_host_predicates() {
    let values = arr(&[4], vec![1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    let nan_mask = match host(&jnp::isnan(&values).unwrap()).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => values.clone(),
        other => panic!("expected bool storage, got {other:?}"),
    };
    assert_eq!(nan_mask, vec![false, true, false, false]);
    let inf_mask = match host(&jnp::isinf(&values).unwrap()).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => values.clone(),
        other => panic!("expected bool storage, got {other:?}"),
    };
    assert_eq!(inf_mask, vec![false, false, true, true]);
}

#[test]
fn clip_supports_single_sided_bounds() {
    let values = arr(&[3], vec![-2.0, 0.5, 3.0]);
    let lower_only = jnp::clip(&values, Some(&arr(&[], vec![0.0])), None).unwrap();
    close(&f32_data(&lower_only), &[0.0, 0.5, 3.0]);
    let upper_only = jnp::clip(&values, None, Some(&arr(&[], vec![1.0]))).unwrap();
    close(&f32_data(&upper_only), &[-2.0, 0.5, 1.0]);

    let ints: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![-5, 0, 7]));
    let int_zero = jnp::astype(&arr(&[], vec![0.0]), DType::Int32).unwrap();
    let clipped = jnp::clip(&ints, Some(&int_zero), None).unwrap();
    match host(&clipped).storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(values) => {
            assert_eq!(values, &vec![0, 0, 7])
        }
        other => panic!("expected i32 storage, got {other:?}"),
    }

    let clipped_none = jnp::clip(&values, None, None).unwrap();
    assert_eq!(host(&clipped_none).storage(), host(&values).storage());
}

#[test]
fn creation_like_and_geomspace_helpers() {
    use jax::_src::ndarray_host::NdArrayScalar;
    let template = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);

    let zl = jnp::zeros_like(&template, None).unwrap();
    assert_eq!(host(&zl).shape(), &[2, 2]);
    close(&f32_data(&zl), &[0.0, 0.0, 0.0, 0.0]);

    let ol = jnp::ones_like(&template, Some(DType::Int32)).unwrap();
    assert_eq!(host(&ol).shape(), &[2, 2]);
    match host(&ol).storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(v) => assert_eq!(v, &vec![1, 1, 1, 1]),
        jax::_src::ndarray_host::NdArrayStorage::I64(v) => assert_eq!(v, &vec![1, 1, 1, 1]),
        other => panic!("expected integer storage, got {other:?}"),
    }

    let fl = jnp::full_like(&template, NdArrayScalar::F32(7.0)).unwrap();
    close(&f32_data(&fl), &[7.0, 7.0, 7.0, 7.0]);

    let gs = jnp::geomspace(1.0, 100.0, 3, true, DType::Float32).unwrap();
    close(&f32_data(&gs), &[1.0, 10.0, 100.0]);
    let gs_neg = jnp::geomspace(-1.0, -100.0, 3, true, DType::Float32).unwrap();
    close(&f32_data(&gs_neg), &[-1.0, -10.0, -100.0]);
    assert!(jnp::geomspace(0.0, 10.0, 3, true, DType::Float32).is_err());
    let gs_opp = f32_data(&jnp::geomspace(-1.0, 10.0, 3, true, DType::Float32).unwrap());
    assert!(gs_opp.iter().all(|v| v.is_nan()));

    let id = jnp::identity(2, DType::Float32).unwrap();
    assert_eq!(host(&id).shape(), &[2, 2]);
    close(&f32_data(&id), &[1.0, 0.0, 0.0, 1.0]);
    let emp = jnp::empty(&[2, 3], DType::Float32).unwrap();
    assert_eq!(host(&emp).shape(), &[2, 3]);
    let emp_l = jnp::empty_like(&emp, None).unwrap();
    assert_eq!(host(&emp_l).shape(), &[2, 3]);

    let m = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    close(&f32_data(&jnp::flipud(&m).unwrap()), &[3.0, 4.0, 1.0, 2.0]);
    close(&f32_data(&jnp::fliplr(&m).unwrap()), &[2.0, 1.0, 4.0, 3.0]);
    assert!(jnp::fliplr(&arr(&[2], vec![1.0, 2.0])).is_err());
    close(&f32_data(&jnp::diagflat(&m, 0).unwrap()), &[
        1.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 3.0, 0.0,
        0.0, 0.0, 0.0, 4.0,
    ]);
    close(&f32_data(&jnp::tri(2, Some(3), 0, DType::Float32).unwrap()), &[
        1.0, 0.0, 0.0,
        1.0, 1.0, 0.0,
    ]);

    let a1 = arr(&[2], vec![1.0, 2.0]);
    let b1 = arr(&[2], vec![3.0, 4.0]);
    close(&f32_data(&jnp::row_stack(&[a1.clone(), b1.clone()]).unwrap()), &[1.0, 2.0, 3.0, 4.0]);
    let cs = jnp::column_stack(&[a1.clone(), b1.clone()]).unwrap();
    assert_eq!(host(&cs).shape(), &[2, 2]);
    close(&f32_data(&cs), &[1.0, 3.0, 2.0, 4.0]);
    let ds = jnp::dstack(&[a1, b1]).unwrap();
    assert_eq!(host(&ds).shape(), &[1, 2, 2]);
    close(&f32_data(&jnp::rot90(&m, 1, (0, 1)).unwrap()), &[2.0, 4.0, 1.0, 3.0]);
    close(&f32_data(&jnp::rot90(&m, 2, (0, 1)).unwrap()), &[4.0, 3.0, 2.0, 1.0]);
    close(&f32_data(&jnp::rot90(&m, 3, (0, 1)).unwrap()), &[3.0, 1.0, 4.0, 2.0]);
    close(&f32_data(&jnp::rot90(&m, 4, (0, 1)).unwrap()), &[1.0, 2.0, 3.0, 4.0]);

    let vs = jnp::vsplit(&m, 2).unwrap();
    assert_eq!(vs.len(), 2);
    close(&f32_data(&vs[0]), &[1.0, 2.0]);
    close(&f32_data(&vs[1]), &[3.0, 4.0]);
    let hs = jnp::hsplit(&m, 2).unwrap();
    close(&f32_data(&hs[0]), &[1.0, 3.0]);
    close(&f32_data(&hs[1]), &[2.0, 4.0]);
    let ds_in = jnp::dstack(&[arr(&[2], vec![1.0, 2.0]), arr(&[2], vec![3.0, 4.0])]).unwrap();
    let ds_out = jnp::dsplit(&ds_in, 2).unwrap();
    assert_eq!(ds_out.len(), 2);
    assert!(jnp::split(&m, 3, 0).is_err());
    close(
        &f32_data(&jnp::append(&arr(&[2], vec![1.0, 2.0]), &arr(&[2], vec![3.0, 4.0]), None).unwrap()),
        &[1.0, 2.0, 3.0, 4.0],
    );

    let deg = arr(&[2], vec![0.0, 180.0]);
    let rad = jnp::deg2rad(&deg).unwrap();
    close(&f32_data(&rad), &[0.0, std::f32::consts::PI]);
    close(&f32_data(&jnp::rad2deg(&rad).unwrap()), &[0.0, 180.0]);
    close(&f32_data(&jnp::radians(&deg).unwrap()), &[0.0, std::f32::consts::PI]);
    close(&f32_data(&jnp::degrees(&rad).unwrap()), &[0.0, 180.0]);
    close(
        &f32_data(&jnp::hypot(&arr(&[1], vec![3.0]), &arr(&[1], vec![4.0])).unwrap()),
        &[5.0],
    );
    close(
        &f32_data(&jnp::logaddexp2(&arr(&[1], vec![1.0]), &arr(&[1], vec![1.0])).unwrap()),
        &[2.0],
    );
    close(&f32_data(&jnp::fabs(&arr(&[2], vec![-3.0, 4.0])).unwrap()), &[3.0, 4.0]);
    close(&f32_data(&jnp::absolute(&arr(&[2], vec![-3.0, 4.0])).unwrap()), &[3.0, 4.0]);
    close(&f32_data(&jnp::log10(&arr(&[2], vec![1.0, 100.0])).unwrap()), &[0.0, 2.0]);
    close(&f32_data(&jnp::fmax(&arr(&[1], vec![2.0]), &arr(&[1], vec![5.0])).unwrap()), &[5.0]);
    close(&f32_data(&jnp::fmin(&arr(&[1], vec![2.0]), &arr(&[1], vec![5.0])).unwrap()), &[2.0]);

    let va = arr(&[2], vec![1.0, 2.0]);
    let vb = arr(&[2], vec![3.0, 4.0]);
    close(&f32_data(&jnp::vdot(&va, &vb).unwrap()), &[11.0]);
    close(&f32_data(&jnp::inner(&va, &vb).unwrap()), &[11.0]);
    close(&f32_data(&jnp::kron(&va, &vb).unwrap()), &[3.0, 4.0, 6.0, 8.0]);
    let ka = arr(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);
    let kb = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let k2 = jnp::kron(&ka, &kb).unwrap();
    assert_eq!(host(&k2).shape(), &[4, 4]);
    close(&f32_data(&k2), &[
        1.0, 2.0, 0.0, 0.0,
        3.0, 4.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 2.0,
        0.0, 0.0, 3.0, 4.0,
    ]);

    close(&f32_data(&jnp::matrix_transpose(&m).unwrap()), &[1.0, 3.0, 2.0, 4.0]);
    assert_eq!(jnp::broadcast_shapes(&[&[2, 1, 4], &[3, 1]]).unwrap(), vec![2, 3, 4]);
    assert!(jnp::broadcast_shapes(&[&[2, 3], &[4, 3]]).is_err());
    let r3 = arr(&[2, 3, 4], (0..24).map(|i| i as f32).collect());
    assert_eq!(host(&jnp::rollaxis(&r3, 2, 0).unwrap()).shape(), &[4, 2, 3]);
    assert_eq!(jnp::ndim(&r3).unwrap(), 3);
    assert_eq!(jnp::shape(&r3).unwrap(), vec![2, 3, 4]);
    assert_eq!(jnp::size(&r3, None).unwrap(), 24);
    assert_eq!(jnp::size(&r3, Some(-1)).unwrap(), 4);
    close(&f32_data(&jnp::ptp(&arr(&[3], vec![2.0, 9.0, 4.0]), None, false).unwrap()), &[7.0]);

    let av_a = arr(&[3], vec![1.0, 2.0, 3.0]);
    let av_w = arr(&[3], vec![1.0, 2.0, 1.0]);
    close(&f32_data(&jnp::average(&av_a, None, None, false).unwrap()), &[2.0]);
    close(&f32_data(&jnp::average(&av_a, None, Some(&av_w), false).unwrap()), &[2.0]);
    let ic = jnp::isclose(&arr(&[2], vec![1.0, 2.0]), &arr(&[2], vec![1.0 + 1e-6, 3.0]), 1e-5, 1e-5).unwrap();
    match host(&ic).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(v) => assert_eq!(v, &vec![true, false]),
        other => panic!("expected bool storage, got {other:?}"),
    }
    let ac = jnp::allclose(&arr(&[2], vec![1.0, 2.0]), &arr(&[2], vec![1.0 + 1e-6, 2.0]), 1e-5, 1e-5).unwrap();
    match host(&ac).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(v) => assert_eq!(v, &vec![true]),
        other => panic!("expected bool storage, got {other:?}"),
    }

    let sb = jnp::signbit(&arr(&[3], vec![-1.0, 0.0, 2.0])).unwrap();
    match host(&sb).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(v) => assert_eq!(v, &vec![true, false, false]),
        other => panic!("expected bool storage, got {other:?}"),
    }
    close(&f32_data(&jnp::sinc(&arr(&[2], vec![0.0, 1.0])).unwrap()), &[1.0, 0.0]);
    close(
        &f32_data(&jnp::heaviside(&arr(&[3], vec![-2.0, 0.0, 2.0]), &arr(&[1], vec![0.5])).unwrap()),
        &[0.0, 0.5, 1.0],
    );

    let special = arr(&[4], vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.0]);
    close(
        &f32_data(&jnp::nan_to_num(&special, 0.0, 9.0, -9.0).unwrap()),
        &[0.0, 9.0, -9.0, 3.0],
    );
    close(
        &f32_data(&jnp::copysign(&arr(&[2], vec![3.0, -4.0]), &arr(&[2], vec![-1.0, 1.0])).unwrap()),
        &[-3.0, 4.0],
    );
    close(&f32_data(&jnp::fix(&arr(&[3], vec![-2.7, 0.5, 3.9])).unwrap()), &[-2.0, 0.0, 3.0]);
    close(&f32_data(&jnp::trunc(&arr(&[3], vec![-2.7, 0.5, 3.9])).unwrap()), &[-2.0, 0.0, 3.0]);
}

#[test]
fn batch_ufuncs_lax_helpers_and_nan_reductions() {
    use jax::_src::numpy::{lax_numpy, reductions, ufuncs};

    // ufuncs batch
    close(&f32_data(&ufuncs::arcsinh(&arr(&[1], vec![0.0])).unwrap()), &[0.0]);
    close(&f32_data(&ufuncs::arccosh(&arr(&[1], vec![1.0])).unwrap()), &[0.0]);
    close(&f32_data(&ufuncs::arctanh(&arr(&[1], vec![0.0])).unwrap()), &[0.0]);
    close(
        &f32_data(&ufuncs::arctan2(&arr(&[1], vec![0.0]), &arr(&[1], vec![1.0])).unwrap()),
        &[0.0],
    );
    close(&f32_data(&ufuncs::real(&arr(&[2], vec![1.0, -2.0])).unwrap()), &[1.0, -2.0]);
    close(&f32_data(&ufuncs::imag(&arr(&[2], vec![1.0, -2.0])).unwrap()), &[0.0, 0.0]);
    close(&f32_data(&ufuncs::conj(&arr(&[2], vec![1.0, -2.0])).unwrap()), &[1.0, -2.0]);
    close(&f32_data(&ufuncs::conjugate(&arr(&[2], vec![1.0, -2.0])).unwrap()), &[1.0, -2.0]);
    close(
        &f32_data(&ufuncs::floor_divide(&arr(&[2], vec![7.0, -7.0]), &arr(&[1], vec![2.0])).unwrap()),
        &[3.0, -4.0],
    );
    close(
        &f32_data(&ufuncs::fmod(&arr(&[2], vec![7.0, -7.0]), &arr(&[1], vec![2.0])).unwrap()),
        &[1.0, -1.0],
    );
    let (dq, dr) = ufuncs::divmod(&arr(&[1], vec![7.0]), &arr(&[1], vec![2.0])).unwrap();
    close(&f32_data(&dq), &[3.0]);
    close(&f32_data(&dr), &[1.0]);
    close(
        &f32_data(
            &ufuncs::ldexp(
                &arr(&[2], vec![1.0, 3.0]),
                &(Arc::new(NdArrayValue::from_vec_i32(vec![2, 1])) as CoreIrValue),
            )
            .unwrap(),
        ),
        &[4.0, 6.0],
    );
    close(
        &f32_data(&ufuncs::rint(&arr(&[4], vec![0.5, 1.5, 2.5, -2.5])).unwrap()),
        &[0.0, 2.0, 2.0, -2.0],
    );
    close(
        &f32_data(&ufuncs::float_power(&arr(&[2], vec![2.0, 3.0]), &arr(&[1], vec![2.0])).unwrap()),
        &[4.0, 9.0],
    );

    // lax_numpy helpers batch
    close(&f32_data(&lax_numpy::round(&arr(&[2], vec![1.234, 5.678]), 2).unwrap()), &[1.23, 5.68]);
    close(&f32_data(&lax_numpy::around(&arr(&[2], vec![1.234, 5.678]), 1).unwrap()), &[1.2, 5.7]);
    close(&f32_data(&lax_numpy::angle(&arr(&[2], vec![1.0, -1.0]), false).unwrap()), &[0.0, std::f32::consts::PI]);
    close(&f32_data(&lax_numpy::angle(&arr(&[2], vec![1.0, -1.0]), true).unwrap()), &[0.0, 180.0]);
    let ba = lax_numpy::broadcast_arrays(&[
        arr(&[1, 3], vec![1.0, 2.0, 3.0]),
        arr(&[2, 1], vec![10.0, 20.0]),
    ])
    .unwrap();
    assert_eq!(host(&ba[0]).shape(), &[2, 3]);
    assert_eq!(host(&ba[1]).shape(), &[2, 3]);
    let as_parts = lax_numpy::array_split(&arr(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]), 3, 0).unwrap();
    assert_eq!(as_parts.len(), 3);
    assert_eq!(host(&as_parts[0]).shape(), &[2]);
    assert_eq!(host(&as_parts[1]).shape(), &[2]);
    assert_eq!(host(&as_parts[2]).shape(), &[1]);
    let us = lax_numpy::unstack(&arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]), 0).unwrap();
    assert_eq!(us.len(), 2);
    close(&f32_data(&us[0]), &[1.0, 2.0]);
    close(&f32_data(&us[1]), &[3.0, 4.0]);
    close(&f32_data(&lax_numpy::trapezoid(&arr(&[3], vec![1.0, 2.0, 3.0]), None, 1.0).unwrap()), &[4.0]);
    let di = lax_numpy::diag_indices(3, 2).unwrap();
    assert_eq!(di.len(), 2);
    assert_eq!(i32_data(&di[0]), vec![0, 1, 2]);
    let (ur, uc) = lax_numpy::triu_indices(2, 0, None).unwrap();
    assert_eq!(i32_data(&ur), vec![0, 0, 1]);
    assert_eq!(i32_data(&uc), vec![0, 1, 1]);
    let (lr, lc) = lax_numpy::tril_indices(2, 0, None).unwrap();
    assert_eq!(i32_data(&lr), vec![0, 1, 1]);
    assert_eq!(i32_data(&lc), vec![0, 0, 1]);
    let dg = lax_numpy::digitize(
        &arr(&[4], vec![0.2, 1.5, 2.0, 3.5]),
        &arr(&[3], vec![1.0, 2.0, 3.0]),
        false,
    )
    .unwrap();
    assert_eq!(i32_data(&dg), vec![0, 1, 2, 3]);
    let ip = lax_numpy::interp(
        &arr(&[3], vec![0.5, 1.5, 5.0]),
        &arr(&[3], vec![1.0, 2.0, 3.0]),
        &arr(&[3], vec![10.0, 20.0, 30.0]),
        Some(-1.0),
        Some(99.0),
    )
    .unwrap();
    close(&f32_data(&ip), &[-1.0, 15.0, 99.0]);
    let uw = lax_numpy::unwrap(
        &arr(&[3], vec![0.0, 3.0, -3.0]),
        None,
        2.0 * std::f64::consts::PI,
    )
    .unwrap();
    assert!(f32_data(&uw)[2] > 3.0);

    // nan reductions batch
    let nan_arr = arr(&[4], vec![1.0, f32::NAN, 3.0, 5.0]);
    close(&f32_data(&reductions::nansum(&nan_arr, None, false).unwrap()), &[9.0]);
    close(&f32_data(&reductions::nanprod(&nan_arr, None, false).unwrap()), &[15.0]);
    close(&f32_data(&reductions::nanmin(&nan_arr, None, false).unwrap()), &[1.0]);
    close(&f32_data(&reductions::nanmax(&nan_arr, None, false).unwrap()), &[5.0]);
    close(&f32_data(&reductions::nanmean(&nan_arr, None, false).unwrap()), &[3.0]);
    close(&f32_data(&reductions::nanvar(&nan_arr, None, 0.0, false).unwrap()), &[8.0 / 3.0]);
    close(
        &f32_data(&reductions::nanstd(&nan_arr, None, 0.0, false).unwrap()),
        &[(8.0_f32 / 3.0).sqrt()],
    );
    close(&f32_data(&reductions::nancumsum(&nan_arr, Some(0)).unwrap()), &[1.0, 1.0, 4.0, 9.0]);
    close(&f32_data(&reductions::nancumprod(&nan_arr, Some(0)).unwrap()), &[1.0, 1.0, 3.0, 15.0]);
}

#[test]
fn batch_setops_stats_signal_and_grid() {
    use jax::_src::numpy::{lax_numpy, reductions, setops};

    // setops
    let s1 = arr(&[4], vec![1.0, 2.0, 3.0, 2.0]);
    let s2 = arr(&[3], vec![2.0, 3.0, 4.0]);
    close(&f32_data(&setops::union1d(&s1, &s2).unwrap()), &[1.0, 2.0, 3.0, 4.0]);
    close(&f32_data(&setops::intersect1d(&s1, &s2).unwrap()), &[2.0, 3.0]);
    close(&f32_data(&setops::setdiff1d(&s1, &s2).unwrap()), &[1.0]);
    close(&f32_data(&setops::setxor1d(&s1, &s2).unwrap()), &[1.0, 4.0]);
    let mem = setops::isin(&s1, &s2, false).unwrap();
    match host(&mem).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(v) => assert_eq!(v, &vec![false, true, true, true]),
        other => panic!("expected bool storage, got {other:?}"),
    }

    // stats reductions
    let st = arr(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    close(&f32_data(&reductions::median(&st).unwrap()), &[3.0]);
    close(&f32_data(&reductions::quantile(&st, 0.25, false).unwrap()), &[2.0]);
    close(&f32_data(&reductions::percentile(&st, 75.0, false).unwrap()), &[4.0]);
    let st_nan = arr(&[4], vec![1.0, f32::NAN, 3.0, 5.0]);
    close(&f32_data(&reductions::nanmedian(&st_nan).unwrap()), &[3.0]);

    // signal / linalg / grid / stats helpers
    close(
        &f32_data(&lax_numpy::convolve(&arr(&[3], vec![1.0, 2.0, 3.0]), &arr(&[2], vec![0.0, 1.0]), "full").unwrap()),
        &[0.0, 1.0, 2.0, 3.0],
    );
    close(
        &f32_data(&lax_numpy::correlate(&arr(&[3], vec![1.0, 2.0, 3.0]), &arr(&[3], vec![0.0, 1.0, 0.5]), "valid").unwrap()),
        &[3.5],
    );
    close(
        &f32_data(&lax_numpy::cross(&arr(&[3], vec![1.0, 0.0, 0.0]), &arr(&[3], vec![0.0, 1.0, 0.0])).unwrap()),
        &[0.0, 0.0, 1.0],
    );
    assert_eq!(
        i32_data(
            &lax_numpy::bincount(
                &(Arc::new(NdArrayValue::from_vec_i32(vec![0, 1, 1, 3])) as CoreIrValue),
                None,
                0,
            )
            .unwrap(),
        ),
        vec![1, 2, 0, 1]
    );
    let (hist, edges) = lax_numpy::histogram(&arr(&[4], vec![0.0, 0.5, 1.5, 2.0]), 2, Some((0.0, 2.0))).unwrap();
    close(&f32_data(&hist), &[2.0, 2.0]);
    close(&f32_data(&edges), &[0.0, 1.0, 2.0]);
    let rmi = lax_numpy::ravel_multi_index(
        &[arr(&[2], vec![0.0, 1.0]), arr(&[2], vec![2.0, 0.0])],
        &[2, 3],
    )
    .unwrap();
    assert_eq!(i32_data(&rmi), vec![2, 3]);
    let ui = lax_numpy::unravel_index(&rmi, &[2, 3]).unwrap();
    assert_eq!(i32_data(&ui[0]), vec![0, 1]);
    assert_eq!(i32_data(&ui[1]), vec![2, 0]);
    let mg = lax_numpy::meshgrid(
        &[arr(&[2], vec![1.0, 2.0]), arr(&[3], vec![10.0, 20.0, 30.0])],
        "xy",
    )
    .unwrap();
    assert_eq!(host(&mg[0]).shape(), &[3, 2]);
    assert_eq!(host(&mg[1]).shape(), &[3, 2]);
    assert_eq!(lax_numpy::nanargmax(&arr(&[4], vec![f32::NAN, 1.0, 5.0, 2.0])).unwrap(), 2);
    assert_eq!(lax_numpy::nanargmin(&arr(&[4], vec![f32::NAN, 1.0, 5.0, 2.0])).unwrap(), 1);
    close(&f32_data(&lax_numpy::gradient(&arr(&[3], vec![1.0, 3.0, 7.0]), 1.0).unwrap()), &[2.0, 3.0, 4.0]);
    let cm = arr(&[2, 3], vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]);
    let cv = lax_numpy::cov(&cm, 1.0).unwrap();
    close(&f32_data(&cv), &[1.0, 2.0, 2.0, 4.0]);
    let cc = lax_numpy::corrcoef(&cm).unwrap();
    close(&f32_data(&cc), &[1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn batch_linalg_and_tensor_contractions() {
    use jax::_src::numpy::{linalg, tensor_contractions};

    let spd = arr(&[2, 2], vec![4.0, 2.0, 2.0, 3.0]);
    let l = linalg::cholesky(&spd).unwrap();
    assert_eq!(host(&l).shape(), &[2, 2]);
    let (q, r) = linalg::qr(&spd, "reduced").unwrap();
    assert!(q.is_some());
    assert_eq!(host(&r).shape(), &[2, 2]);
    let (u, s, vt) = linalg::svd(&spd, false, true).unwrap();
    assert!(u.is_some() && vt.is_some());
    assert_eq!(host(&s).shape(), &[2]);
    let (w, v) = linalg::eigh(&spd).unwrap();
    assert_eq!(host(&w).shape(), &[2]);
    assert!(v.is_some());
    let w_only = linalg::eigvalsh(&spd).unwrap();
    assert_eq!(host(&w_only).shape(), &[2]);
    let (sign, logabs) = linalg::slogdet(&spd).unwrap();
    close(&f32_data(&sign), &[1.0]);
    close(&f32_data(&logabs), &[8.0_f32.ln()]);
    close(&f32_data(&linalg::trace(&spd).unwrap()), &[7.0]);
    close(&f32_data(&linalg::diagonal(&spd, 0).unwrap()), &[4.0, 3.0]);
    close(&f32_data(&linalg::matrix_transpose(&arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])).unwrap()), &[1.0, 3.0, 2.0, 4.0]);
    close(
        &f32_data(&linalg::cross(&arr(&[3], vec![1.0, 0.0, 0.0]), &arr(&[3], vec![0.0, 1.0, 0.0])).unwrap()),
        &[0.0, 0.0, 1.0],
    );
    close(
        &f32_data(&linalg::outer(&arr(&[2], vec![1.0, 2.0]), &arr(&[2], vec![3.0, 4.0])).unwrap()),
        &[3.0, 4.0, 6.0, 8.0],
    );
    close(
        &f32_data(&linalg::vecdot(&arr(&[2], vec![1.0, 2.0]), &arr(&[2], vec![3.0, 4.0])).unwrap()),
        &[11.0],
    );
    close(
        &f32_data(&tensor_contractions::tensordot(&arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]), &arr(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]), &[1], &[0]).unwrap()),
        &[1.0, 2.0, 3.0, 4.0],
    );
    close(
        &f32_data(&tensor_contractions::vecdot(&arr(&[2], vec![1.0, 2.0]), &arr(&[2], vec![3.0, 4.0])).unwrap()),
        &[11.0],
    );
}

#[test]
fn batch_indices_and_filters() {
    use jax::_src::numpy::{lax_numpy, reductions};

    assert!(lax_numpy::isscalar(&arr(&[], vec![1.0])).unwrap());
    assert!(!lax_numpy::isscalar(&arr(&[1], vec![1.0])).unwrap());
    let ic = lax_numpy::iscomplex(&arr(&[2], vec![1.0, 2.0])).unwrap();
    match host(&ic).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(v) => assert_eq!(v, &vec![false, false]),
        other => panic!("expected bool storage, got {other:?}"),
    }
    let ir = lax_numpy::isreal(&arr(&[2], vec![1.0, 2.0])).unwrap();
    match host(&ir).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(v) => assert_eq!(v, &vec![true, true]),
        other => panic!("expected bool storage, got {other:?}"),
    }
    close(&f32_data(&lax_numpy::ediff1d(&arr(&[4], vec![1.0, 2.0, 4.0, 7.0])).unwrap()), &[1.0, 2.0, 3.0]);
    assert_eq!(i32_data(&lax_numpy::flatnonzero(&arr(&[5], vec![0.0, 3.0, 0.0, -1.0, 0.0])).unwrap()), vec![1, 3]);
    let grid = lax_numpy::indices(&[2, 3]).unwrap();
    assert_eq!(host(&grid).shape(), &[2, 2, 3]);
    assert_eq!(i32_data(&grid), vec![0, 0, 0, 1, 1, 1, 0, 1, 2, 0, 1, 2]);

    let m = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let dif = lax_numpy::diag_indices_from(&m).unwrap();
    assert_eq!(dif.len(), 2);
    assert_eq!(i32_data(&dif[0]), vec![0, 1]);
    let (ur, uc) = lax_numpy::triu_indices_from(&m, 0).unwrap();
    assert_eq!(i32_data(&ur), vec![0, 0, 1]);
    assert_eq!(i32_data(&uc), vec![0, 1, 1]);
    let (lr, lc) = lax_numpy::tril_indices_from(&m, 0).unwrap();
    assert_eq!(i32_data(&lr), vec![0, 1, 1]);
    assert_eq!(i32_data(&lc), vec![0, 0, 1]);
    close(
        &f32_data(&lax_numpy::trim_zeros(&arr(&[6], vec![0.0, 0.0, 1.0, 2.0, 0.0, 0.0]), "fb").unwrap()),
        &[1.0, 2.0],
    );
    close(
        &f32_data(&lax_numpy::extract(&arr(&[4], vec![0.0, 1.0, 0.0, 1.0]), &arr(&[4], vec![10.0, 20.0, 30.0, 40.0])).unwrap()),
        &[20.0, 40.0],
    );
    close(
        &f32_data(&lax_numpy::compress(&arr(&[2], vec![0.0, 1.0]), &m, Some(0)).unwrap()),
        &[3.0, 4.0],
    );
    let nz = reductions::count_nonzero(&arr(&[4], vec![0.0, 1.0, 0.0, 2.0]), None, false).unwrap();
    match host(&nz).storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(v) => assert_eq!(v, &vec![2]),
        jax::_src::ndarray_host::NdArrayStorage::I64(v) => assert_eq!(v, &vec![2]),
        other => panic!("expected int storage, got {other:?}"),
    }
}

#[test]
fn bitwise_and_shift_ufuncs() {
    use jax::_src::ndarray_host::NdArrayStorage;
    use jax::_src::numpy::ufuncs;

    let a = Arc::new(NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![6, 3])).unwrap()) as CoreIrValue;
    let b = Arc::new(NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![3, 5])).unwrap()) as CoreIrValue;
    let s = Arc::new(NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![1, 2])).unwrap()) as CoreIrValue;

    assert_eq!(i32_data(&ufuncs::bitwise_and(&a, &b).unwrap()), vec![2, 1]);
    assert_eq!(i32_data(&ufuncs::bitwise_or(&a, &b).unwrap()), vec![7, 7]);
    assert_eq!(i32_data(&ufuncs::bitwise_xor(&a, &b).unwrap()), vec![5, 6]);
    assert_eq!(i32_data(&ufuncs::invert(&a).unwrap()), vec![!6, !3]);
    assert_eq!(i32_data(&ufuncs::bitwise_not(&a).unwrap()), vec![!6, !3]);
    assert_eq!(i32_data(&ufuncs::bitwise_invert(&a).unwrap()), vec![!6, !3]);
    assert_eq!(i32_data(&ufuncs::left_shift(&a, &s).unwrap()), vec![12, 12]);
    assert_eq!(i32_data(&ufuncs::right_shift(&a, &s).unwrap()), vec![3, 0]);
}

#[test]
fn batch_shape_bits_and_partition() {
    use jax::_src::numpy::{lax_numpy, sorting};

    close(
        &f32_data(&lax_numpy::histogram_bin_edges(&arr(&[3], vec![0.0, 1.0, 2.0]), 2, Some((0.0, 2.0))).unwrap()),
        &[0.0, 1.0, 2.0],
    );
    let r = lax_numpy::resize(&arr(&[2], vec![1.0, 2.0]), &[2, 3]).unwrap();
    assert_eq!(host(&r).shape(), &[2, 3]);
    close(&f32_data(&r), &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    let v = lax_numpy::vander(&arr(&[2], vec![2.0, 3.0]), Some(3), true).unwrap();
    assert_eq!(host(&v).shape(), &[2, 3]);
    close(&f32_data(&v), &[1.0, 2.0, 4.0, 1.0, 3.0, 9.0]);
    let bits_in = Arc::new(NdArrayValue::from_storage(
        vec![8],
        jax::_src::ndarray_host::NdArrayStorage::U8(vec![1, 0, 1, 0, 0, 0, 0, 1]),
    ).unwrap()) as CoreIrValue;
    let packed = lax_numpy::packbits(&bits_in, "big").unwrap();
    assert_eq!(
        host(&packed).storage(),
        &jax::_src::ndarray_host::NdArrayStorage::U8(vec![0b1010_0001])
    );
    let unpacked = lax_numpy::unpackbits(&packed, "big").unwrap();
    assert_eq!(
        host(&unpacked).storage(),
        &jax::_src::ndarray_host::NdArrayStorage::U8(vec![1, 0, 1, 0, 0, 0, 0, 1])
    );
    close(&f32_data(&lax_numpy::delete(&arr(&[4], vec![1.0, 2.0, 3.0, 4.0]), &[1, -1]).unwrap()), &[1.0, 3.0]);
    close(&f32_data(&lax_numpy::insert(&arr(&[3], vec![1.0, 2.0, 3.0]), 1, &arr(&[2], vec![9.0, 8.0])).unwrap()), &[1.0, 9.0, 8.0, 2.0, 3.0]);
    close(
        &f32_data(&lax_numpy::choose(&arr(&[3], vec![0.0, 1.0, 0.0]), &[arr(&[3], vec![10.0, 20.0, 30.0]), arr(&[3], vec![100.0, 200.0, 300.0])]).unwrap()),
        &[10.0, 200.0, 30.0],
    );
    close(&f32_data(&sorting::partition(&arr(&[4], vec![3.0, 1.0, 4.0, 2.0]), 2, 0).unwrap()), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(i32_data(&sorting::argpartition(&arr(&[4], vec![3.0, 1.0, 4.0, 2.0]), 2, 0).unwrap()), vec![1, 3, 0, 2]);
}

#[test]
fn batch_indexing_and_polynomial_roots() {
    use jax::_src::ndarray_host::NdArrayStorage;
    use jax::_src::numpy::{indexing, polynomial};

    let a = arr(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    // Upstream `jnp.put` only accepts mode=None (""), "clip", or "wrap";
    // "raise" -> NotImplementedError, anything else (including "drop") -> ValueError.
    assert!(matches!(
        indexing::put(&a, &[0, 3], &arr(&[2], vec![9.0, 8.0]), "raise"),
        Err(jax::_src::core::CoreIrError::Source(err))
            if err.class == jax::_src::core::SourceErrorClass::NotImplementedError
    ));
    assert!(matches!(
        indexing::put(&a, &[0], &arr(&[1], vec![9.0]), "bogus"),
        Err(jax::_src::core::CoreIrError::Source(err))
            if err.class == jax::_src::core::SourceErrorClass::ValueError
    ));
    assert!(matches!(
        indexing::put(&a, &[0], &arr(&[1], vec![9.0]), "drop"),
        Err(jax::_src::core::CoreIrError::Source(err))
            if err.class == jax::_src::core::SourceErrorClass::ValueError
    ));
    close(
        &f32_data(&indexing::put(&a, &[0, 3, 99], &arr(&[3], vec![9.0, 8.0, 7.0]), "").unwrap()),
        &[9.0, 2.0, 3.0, 8.0],
    );

    // Mixed complex / real true_divide splits real and imag (no NaN from complex division by inf).
    let c_inf = Arc::new(
        NdArrayValue::from_storage(
            vec![],
            NdArrayStorage::C64(vec![num_complex::Complex32::new(1.0, f32::INFINITY)]),
        )
        .unwrap(),
    ) as CoreIrValue;
    let r_two = Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![2.0])).unwrap()) as CoreIrValue;
    let c_div = jnp::true_divide(&c_inf, &r_two).unwrap();
    assert_eq!(
        host(&c_div).storage(),
        &NdArrayStorage::C64(vec![num_complex::Complex32::new(0.5, f32::INFINITY)])
    );

    // remainder / mod_ / divmod / true_divide / linspace int32 / quantile complex regressions
    let i_neg7 = Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![-7])).unwrap()) as CoreIrValue;
    let i_3 = Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![3])).unwrap()) as CoreIrValue;
    let i_2 = Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![2])).unwrap()) as CoreIrValue;
    assert_eq!(host(&jnp::remainder(&i_neg7, &i_3).unwrap()).storage(), &NdArrayStorage::I32(vec![2]));
    assert_eq!(host(&jnp::mod_(&i_neg7, &i_3).unwrap()).storage(), &NdArrayStorage::I32(vec![2]));
    let (q_dm, r_dm) = jnp::divmod(&i_neg7, &i_3).unwrap();
    assert_eq!(host(&q_dm).storage(), &NdArrayStorage::I32(vec![-3]));
    assert_eq!(host(&r_dm).storage(), &NdArrayStorage::I32(vec![2]));
    close(&f32_data(&jnp::true_divide(&i_3, &i_2).unwrap()), &[1.5]);
    assert_eq!(
        host(&jnp::linspace(-1.0, 0.0, 3, true, DType::Int32).unwrap()).storage(),
        &NdArrayStorage::I32(vec![-1, -1, 0])
    );
    let c_arr = Arc::new(
        NdArrayValue::from_storage(
            vec![2],
            NdArrayStorage::C64(vec![num_complex::Complex32::new(1.0, 2.0), num_complex::Complex32::new(3.0, 4.0)]),
        )
        .unwrap(),
    ) as CoreIrValue;
    let q_err = jax::_src::numpy::reductions::quantile(&c_arr, 0.5, false).unwrap_err();
    assert!(q_err.to_string().contains("quantile does not support complex input"));
    close(
        &f32_data(&indexing::place(&a, &arr(&[4], vec![0.0, 1.0, 0.0, 1.0]), &arr(&[2], vec![7.0, 6.0])).unwrap()),
        &[1.0, 7.0, 3.0, 6.0],
    );
    let m = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let idx = Arc::new(NdArrayValue::from_storage(vec![2, 1], NdArrayStorage::I32(vec![1, 0])).unwrap()) as CoreIrValue;
    let vals = arr(&[2, 1], vec![9.0, 8.0]);
    close(
        &f32_data(&indexing::put_along_axis(&m, &idx, &vals, 1).unwrap()),
        &[1.0, 9.0, 8.0, 4.0],
    );

    // (x - 1)(x - 2)(x - 3) = x^3 - 6x^2 + 11x - 6
    let r = polynomial::roots(&[1.0, -6.0, 11.0, -6.0], true);
    assert_eq!(r.len(), 3);
    assert!((r[0].0 - 1.0).abs() < 1e-6 && r[0].1.abs() < 1e-6);
    assert!((r[1].0 - 2.0).abs() < 1e-6 && r[1].1.abs() < 1e-6);
    assert!((r[2].0 - 3.0).abs() < 1e-6 && r[2].1.abs() < 1e-6);
}

#[test]
fn batch_float_decomp_and_ix() {
    use jax::_src::numpy::lax_numpy;

    let (frac, integ) = lax_numpy::modf(&arr(&[2], vec![2.75, -1.5])).unwrap();
    close(&f32_data(&frac), &[0.75, -0.5]);
    close(&f32_data(&integ), &[2.0, -1.0]);

    let (m, e) = lax_numpy::frexp(&arr(&[2], vec![8.0, 0.0])).unwrap();
    close(&f32_data(&m), &[0.5, 0.0]);
    assert_eq!(i32_data(&e), vec![4, 0]);

    let na = lax_numpy::nextafter(&arr(&[1], vec![1.0]), &arr(&[1], vec![2.0])).unwrap();
    assert!(f32_data(&na)[0] > 1.0);
    let sp = lax_numpy::spacing(&arr(&[1], vec![1.0])).unwrap();
    assert!((f32_data(&sp)[0] - f32::EPSILON).abs() < 1e-10);

    let ix = lax_numpy::ix_(&[arr(&[2], vec![1.0, 2.0]), arr(&[3], vec![10.0, 20.0, 30.0])]).unwrap();
    assert_eq!(host(&ix[0]).shape(), &[2, 1]);
    assert_eq!(host(&ix[1]).shape(), &[1, 3]);
}
