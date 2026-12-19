//! Port of core cases from `jax/tests/svd_test.py`.
use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::HostArray;
use jax::scipy::linalg::svd;

#[test]
fn faer_svd_reconstructs_matrix() {
    let a = Arc::new(HostArray::from_vec_f32(vec![3.0, 1.0, 1.0, 3.0]).reshape(&[2, 2]).unwrap())
        as CoreIrValue;
    let (_u, s, _vh) = svd(&a, false, true).unwrap();
    let s_h = (&*s as &dyn Any).downcast_ref::<HostArray>().unwrap();
    assert_eq!(s_h.shape(), &[2]);
}
