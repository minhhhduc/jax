//! Port of `jax/tests/shape_poly_test.py`.

use jax::_src::export::shape_poly::symbolic_shape;

#[test]
fn symbolic_shape_parses_mixed_static_and_symbolic_dims() {
    let dims = symbolic_shape("b, 4, n").unwrap();
    assert_eq!(dims.len(), 3);
}
