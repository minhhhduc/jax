//! Port of `jax/tests/lax_vmap_op_test.py`.

use jax::_src::numpy::vectorize::parse_gufunc_signature;

#[test]
fn gufunc_signature_for_outer_product() {
    let sig = parse_gufunc_signature("(m),(n)->(m,n)").unwrap();
    assert_eq!(sig.inputs.len(), 2);
    assert_eq!(sig.outputs.len(), 1);
}
