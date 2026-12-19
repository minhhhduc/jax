//! Port of `jax/tests/lax_numpy_vectorize_test.py`.

use jax::_src::numpy::vectorize::parse_gufunc_signature;

#[test]
fn parse_gufunc_signature_handles_matmul() {
    let sig = parse_gufunc_signature("(m,n),(n,p)->(m,p)").unwrap();
    assert_eq!(sig.inputs.len(), 2);
    assert_eq!(sig.outputs.len(), 1);
}
