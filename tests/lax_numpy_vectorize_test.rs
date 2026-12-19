//! Port of `jax/tests/lax_numpy_vectorize_test.py`.

use jax::_src::numpy::vectorize::parse_gufunc_signature;

#[test]
fn parse_gufunc_signature_handles_matmul() {
    let sig = parse_gufunc_signature("(m,n),(n,p)->(m,p)").unwrap();
    assert_eq!(sig.inputs.len(), 2);
    assert_eq!(sig.outputs.len(), 1);
}

#[test]
fn parse_input_dimensions_and_update_dim_sizes() {
    use std::collections::BTreeMap;
    use jax::_src::numpy::vectorize::{parse_input_dimensions, update_dim_sizes};

    let sig = parse_gufunc_signature("(m,n),(n,p)->(m,p)").unwrap();
    let (bshape, dims) = parse_input_dimensions(
        &[&[2, 1, 3, 4], &[5, 4, 6]],
        &sig.inputs,
        "matmul",
    )
    .unwrap();
    assert_eq!(bshape, vec![2, 5]);
    assert_eq!(dims.get("m"), Some(&3));
    assert_eq!(dims.get("n"), Some(&4));
    assert_eq!(dims.get("p"), Some(&6));

    // Wrong arg count -> TypeError
    assert!(parse_input_dimensions(&[&[3, 4]], &sig.inputs, "").is_err());
    // Inconsistent core dim -> ValueError
    assert!(parse_input_dimensions(&[&[3, 4], &[7, 6]], &sig.inputs, "").is_err());

    let mut d = BTreeMap::new();
    assert!(update_dim_sizes(&mut d, &[3, 4], &sig.outputs[0], "", false).is_ok());
    assert!(update_dim_sizes(&mut d, &[1, 3, 4], &sig.outputs[0], "", false).is_err());
}
