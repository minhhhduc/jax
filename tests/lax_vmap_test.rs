//! Port of `jax/tests/lax_vmap_test.py`.

use jax::_src::numpy::vectorize::parse_gufunc_signature;

#[test]
fn gufunc_signature_for_batched_vector_norm() {
    let sig = parse_gufunc_signature("(n)->()").unwrap();
    assert_eq!(sig.inputs.len(), 1);
    assert_eq!(sig.outputs.len(), 1);
}
