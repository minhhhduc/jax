//! Port of `jax/tests/local_wheel_smoke_test.py` (Python-free crate smoke test).

#[test]
fn rust_jax_crate_links_without_python_runtime() {
    assert_eq!(jax::_src::numpy::array_api_metadata::ARRAY_API_VERSION, "2025.12");
}
