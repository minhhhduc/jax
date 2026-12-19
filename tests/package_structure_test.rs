//! Port of `jax/tests/package_structure_test.py`.

#[test]
fn top_level_jax_modules_are_exported() {
    let _ = std::any::type_name::<jax::experimental::sparse::CSR>();
    let _ = std::any::type_name::<jax::experimental::transfer::TransferRequest>();
    let _ = std::any::type_name::<jax::experimental::mosaic::MosaicConfig>();
    let _ = jax::_src::linalg_adapter::det as fn(&[f64], usize) -> f64;
}
