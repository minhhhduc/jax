//! Public lax binding surface (`lax.abs`, `lax.add`, `lax.reshape`, ...).

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::lax::lax;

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
        HostStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn bool_data(value: &CoreIrValue) -> Vec<bool> {
    match host(value).storage() {
        HostStorage::Bool(values) => values.clone(),
        other => panic!("expected bool storage, got {other:?}"),
    }
}

#[test]
fn elementwise_bindings_expose_the_primitive_rules() {
    let x = arr(&[2], vec![1.0, -4.0]);
    let y = arr(&[2], vec![2.0, 2.0]);

    assert_eq!(f32_data(&lax::abs(&x).unwrap()), vec![1.0, 4.0]);
    assert_eq!(f32_data(&lax::neg(&x).unwrap()), vec![-1.0, 4.0]);
    assert_eq!(f32_data(&lax::add(&x, &y).unwrap()), vec![3.0, -2.0]);
    assert_eq!(f32_data(&lax::sub(&x, &y).unwrap()), vec![-1.0, -6.0]);
    assert_eq!(f32_data(&lax::mul(&x, &y).unwrap()), vec![2.0, -8.0]);
    assert_eq!(f32_data(&lax::div(&x, &y).unwrap()), vec![0.5, -2.0]);
    assert_eq!(f32_data(&lax::pow(&y, &y).unwrap()), vec![4.0, 4.0]);
    assert_eq!(f32_data(&lax::max(&x, &y).unwrap()), vec![2.0, 2.0]);
    assert_eq!(f32_data(&lax::min(&x, &y).unwrap()), vec![1.0, -4.0]);
    let as_f64 = lax::convert_element_type(&x, DType::Float64).unwrap();
    assert_eq!(host(&as_f64).dtype(), DType::Float64);
    match host(&as_f64).storage() {
        HostStorage::F64(values) => assert_eq!(values, &vec![1.0, -4.0]),
        other => panic!("expected f64 storage, got {other:?}"),
    }
}

#[test]
fn shape_bindings_preserve_layout() {
    let x = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);

    let reshaped = lax::reshape(&x, &[4]).unwrap();
    assert_eq!(host(&reshaped).shape(), &[4]);
    assert_eq!(f32_data(&reshaped), vec![1.0, 2.0, 3.0, 4.0]);

    let transposed = lax::transpose(&x, &[1, 0]).unwrap();
    assert_eq!(f32_data(&transposed), vec![1.0, 3.0, 2.0, 4.0]);

    let broadcast = lax::broadcast_in_dim(&arr(&[2], vec![1.0, 2.0]), &[2, 2], &[1]).unwrap();
    assert_eq!(host(&broadcast).shape(), &[2, 2]);
    assert_eq!(f32_data(&broadcast), vec![1.0, 2.0, 1.0, 2.0]);

    let concatenated = lax::concatenate(&[x.clone(), x.clone()], 0).unwrap();
    assert_eq!(host(&concatenated).shape(), &[4, 2]);

    let squeezed = lax::squeeze(&arr(&[1, 3, 1], vec![1.0, 2.0, 3.0]), &[0, 2]).unwrap();
    assert_eq!(host(&squeezed).shape(), &[3]);

    let sliced = lax::slice(&x, &[0, 1], &[2, 2], None).unwrap();
    assert_eq!(host(&sliced).shape(), &[2, 1]);
    assert_eq!(f32_data(&sliced), vec![2.0, 4.0]);

    let reversed = lax::rev(&arr(&[3], vec![1.0, 2.0, 3.0]), &[0]).unwrap();
    assert_eq!(f32_data(&reversed), vec![3.0, 2.0, 1.0]);
}

#[test]
fn clamp_and_select_follow_source_argument_order() {
    let operand = arr(&[3], vec![-2.0, 0.5, 3.0]);
    let clamped = lax::clamp(&arr(&[], vec![-1.0]), &operand, &arr(&[], vec![1.0])).unwrap();
    assert_eq!(f32_data(&clamped), vec![-1.0, 0.5, 1.0]);

    let predicate = lax::gt(&arr(&[2], vec![1.0, 3.0]), &arr(&[2], vec![2.0, 2.0])).unwrap();
    let selected = lax::select(
        &predicate,
        &arr(&[2], vec![1.0, 2.0]),
        &arr(&[2], vec![3.0, 4.0]),
    )
    .unwrap();
    assert_eq!(f32_data(&selected), vec![3.0, 2.0]);
    assert_eq!(bool_data(&predicate), vec![false, true]);
    let _ = bool_data;
}
