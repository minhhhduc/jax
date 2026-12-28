//! Contract checks for `jax._src.tpu.linalg` wrappers.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::NdArrayValue;
use jax::_src::tpu::linalg::eigh::{EighOptions, eigh};
use jax::_src::tpu::linalg::qdwh::{QdwhOptions, qdwh};
use jax::_src::tpu::linalg::stack::Stack;
use jax::_src::tpu::linalg::svd::{SvdOptions, svd};

fn array(shape: &[usize], values: Vec<f64>) -> CoreIrValue {
    Arc::new(
        NdArrayValue::from_vec_f64(values)
            .reshape(&shape.iter().map(|&size| size as isize).collect::<Vec<_>>())
            .unwrap(),
    ) as CoreIrValue
}

fn values(value: &CoreIrValue) -> Vec<f64> {
    let array = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match array.storage() {
        jax::_src::ndarray_host::NdArrayStorage::F32(values) => {
            values.iter().map(|&value| f64::from(value)).collect()
        }
        jax::_src::ndarray_host::NdArrayStorage::F64(values) => values.clone(),
        other => panic!("unexpected storage: {other:?}"),
    }
}

#[test]
fn tpu_eigh_validates_and_slices_contract() {
    let h = array(&[3, 3], vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);
    let options = EighOptions {
        subset_by_index: Some((1, 3)),
        ..Default::default()
    };
    let (w, v) = eigh(&h, options).unwrap();
    assert_eq!(values(&w), vec![2.0, 3.0]);
    assert_eq!(
        (&*v as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .shape(),
        &[3, 2]
    );
}

#[test]
fn tpu_svd_preserves_subset_and_compute_uv_contract() {
    let a = array(&[2, 2], vec![3.0, 0.0, 0.0, 5.0]);
    let options = SvdOptions {
        subset_by_index: Some((0, 1)),
        ..Default::default()
    };
    let (u, s, vh) = svd(&a, options).unwrap();
    assert_eq!(values(&s), vec![5.0]);
    assert_eq!(
        (&*u.unwrap() as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .shape(),
        &[2, 1]
    );
    assert_eq!(
        (&*vh.unwrap() as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .shape(),
        &[1, 2]
    );

    let values_only = SvdOptions {
        compute_uv: false,
        ..Default::default()
    };
    let (u, s, vh) = svd(&a, values_only).unwrap();
    assert!(u.is_none() && vh.is_none());
    assert_eq!(values(&s).len(), 2);
}

#[test]
fn qdwh_returns_polar_contract_and_stack_is_functional() {
    let a = array(&[2, 2], vec![3.0, 0.0, 0.0, 5.0]);
    let (u, h, iterations, converged) = qdwh(&a, QdwhOptions::default()).unwrap();
    assert_eq!(
        (&*u as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .shape(),
        &[2, 2]
    );
    let h_values = values(&h);
    assert!((h_values[0] - 3.0).abs() < 1e-12);
    assert!(h_values[1].abs() < 1e-12);
    assert!(h_values[2].abs() < 1e-12);
    assert!((h_values[3] - 5.0).abs() < 1e-12);
    assert_eq!(iterations, 1);
    assert!(converged);

    let empty = Stack::create(2, 0_i32);
    let one = empty.push(7).unwrap();
    let two = one.push(9).unwrap();
    assert!(!two.empty());
    assert_eq!(two.pop().unwrap().0, 9);
    let (size, data) = two.flatten();
    assert_eq!(Stack::unflatten(size, data).unwrap(), two);
    assert!(two.push(11).is_err());
}
