use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::numpy as jnp;
use jax::scipy::cluster::vq::{vq, vq_with_options};

#[test]
fn vq_array_api_and_core_compat() {
    let obs = jnp::array([[1.1f32, 2.1, 3.1], [5.9, 4.8, 6.2]]);
    let cb = jnp::array([
        [1.0f32, 2.0, 3.0],
        [2.0, 3.0, 4.0],
        [3.0, 4.0, 5.0],
        [4.0, 5.0, 6.0],
    ]);
    let (codes, dists): (jax::Array, jax::Array) = vq(&obs, &cb);
    assert_eq!(codes.shape(), vec![2]);
    assert_eq!(dists.shape(), vec![2]);
    let (codes2, dists2): (jax::Array, jax::Array) = vq_with_options(&obs, &cb, false);
    assert_eq!(codes2.shape(), vec![2]);
    assert_eq!(dists2.shape(), vec![2]);

    // Higher-ranked fn-pointer backwards compatibility for &CoreIrValue.
    let _f1: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
    ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = vq;
    let _f2: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
        bool,
    ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = vq_with_options;
}
