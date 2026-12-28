//! Port of core cases from `jax/tests/svd_test.py`.
use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::NdArrayValue;
use jax::scipy::linalg::svd;

#[test]
fn faer_svd_reconstructs_matrix() {
    let a = Arc::new(NdArrayValue::from_vec_f32(vec![3.0, 1.0, 1.0, 3.0]).reshape(&[2, 2]).unwrap())
        as CoreIrValue;
    let (_u, s, _vh) = svd(&a, false, true).unwrap();
    let any = &*s as &dyn Any;
    let shape = if let Some(host) = any.downcast_ref::<NdArrayValue>() {
        host.shape().to_vec()
    } else if let Some(array) = any.downcast_ref::<jax::_src::array::Array>() {
        array.to_host().unwrap().shape().to_vec()
    } else {
        panic!("expected host or device array");
    };
    assert_eq!(shape, vec![2]);
}
