//! Port of `jax/tests/lax_numpy_einsum_test.py`.

use jax::_src::numpy::einsum::einsum;

#[test]
fn einsum_matrix_multiply_matches_reference() {
    let a = vec![1.0_f64, 2.0, 3.0, 4.0];
    let b = vec![5.0_f64, 6.0, 7.0, 8.0];
    let (shape, values) = einsum("ij,jk->ik", &[(&[2, 2], &a), (&[2, 2], &b)]).unwrap();
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(values, vec![19.0, 22.0, 43.0, 50.0]);
}
