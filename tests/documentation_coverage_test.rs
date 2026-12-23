//! Port of `jax/tests/documentation_coverage_test.py`.

#[test]
fn public_facade_modules_are_accessible() {
    let _ = std::any::type_name::<jax::experimental::sparse::BCOO>();
    let _ = std::any::type_name::<jax::experimental::sparse::CSR>();
    let _ = std::any::type_name::<jax::scipy::spatial::transform::Rotation>();
}
