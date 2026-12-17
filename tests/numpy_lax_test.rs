//! Eager `jax.numpy` elementwise and shape operations over host arrays.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::host_array::HostArray;
use jax::numpy::lax_numpy as jnp;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(HostArray::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host(value: &CoreIrValue) -> &HostArray {
    (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray")
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    match host(value).storage() {
        jax::_src::host_array::HostStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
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
        jax::_src::host_array::HostStorage::Bool(values) => values.clone(),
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
