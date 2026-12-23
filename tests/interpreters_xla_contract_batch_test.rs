use jax::interpreters::xla::{
    Backend, apply_primitive, canonicalize_dtype_handlers, has_xla_export,
};
use jax::_src::core::CoreIrError;

#[test]
fn xla_facade_preserves_source_exports_and_native_boundaries() {
    assert!(has_xla_export("apply_primitive"));
    assert!(has_xla_export("canonicalize_dtype_handlers"));
    assert!(has_xla_export("Backend"));
    let _ = std::any::type_name::<Backend>();
    assert!(matches!(
        apply_primitive("add"),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        canonicalize_dtype_handlers(),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
}
