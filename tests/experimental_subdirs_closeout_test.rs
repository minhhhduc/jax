//! Tests for expanded `experimental/{roofline, compilation_cache, key_reuse, array_serialization, colocated_python, source_mapper}`.

#[test]
fn experimental_subdir_modules_are_exported() {
    let _ = std::any::type_name::<jax::experimental::roofline::roofline::RooflineResult>();
    let _ = std::any::type_name::<jax::experimental::roofline::rooflines::RooflineResult>();
    let _ = std::any::type_name::<jax::experimental::key_reuse::_core::KeyReuseTracker>();
    assert_eq!(
        jax::experimental::array_serialization::tensorstore_impl::TENSORSTORE_BACKEND,
        "rust-native"
    );
    assert_eq!(
        jax::experimental::colocated_python::func_backend::BACKEND_KIND,
        "func"
    );
    assert_eq!(
        jax::experimental::colocated_python::obj_backend::BACKEND_KIND,
        "obj"
    );
    let _ = std::any::type_name::<jax::experimental::source_mapper::mlir::SourceMap>();
}
