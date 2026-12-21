use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::{debug, errors, typing, version};

#[test]
fn public_debug_and_typing_facades_match_source_names() {
    assert!(debug::has_debug_export("callback"));
    assert!(debug::has_debug_export("breakpoint"));
    assert!(typing::has_typing_export("ArrayLike"));
    assert!(typing::has_typing_export("DTypeLike"));

    let _: Option<typing::ArrayLike> = None;
    let _: Option<typing::DTypeLike> = None;
}

#[test]
fn public_error_facade_preserves_source_error_taxonomy() {
    assert!(errors::has_errors_export("ConcretizationTypeError"));
    assert!(errors::has_errors_export("JaxRuntimeError"));
    assert_eq!(errors::JaxprTypeError, SourceErrorClass::JaxprTypeError);
    assert_eq!(errors::TracerBoolConversionError, SourceErrorClass::ConcretizationTypeError);
}

#[test]
fn public_version_facade_exposes_baseline_and_explicit_boundaries() {
    assert_eq!(version::__version__, "0.12.1");
    assert!(version::has_version_export("__version_info__"));
    assert!(matches!(
        debug::native_boundary("visualize_sharding"),
        CoreIrError::UnsupportedProvider {
            operation: "visualize_sharding"
        }
    ));
}
