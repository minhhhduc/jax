use jax::extend::core::{self, primitives};

#[test]
fn extend_core_exports_and_source_error_aliases_are_available() {
    assert!(core::has_core_export("Jaxpr"));
    assert!(core::has_core_export("eval_jaxpr_transpose"));
    assert!(core::array_types.contains(&"ndarray"));
    assert!(core::array_types.contains(&"TypedNdArray"));
    let _transpose = core::eval_jaxpr_transpose;
    assert_eq!(
        core::JaxprTypeError,
        jax::_src::core::SourceErrorClass::JaxprTypeError
    );
    assert_eq!(core::Token::default(), core::AbstractToken);
    assert!(primitives::has_primitive_export("add_p"));
    assert!(primitives::has_primitive_export("custom_jvp_call_p"));
}

#[test]
fn missing_native_primitives_still_have_stable_frontend_descriptors() {
    assert_eq!(primitives::call_p().name().unwrap(), "call");
    assert!(primitives::call_p().call_primitive());
    assert_eq!(primitives::closed_call_p().name().unwrap(), "closed_call");
    assert_eq!(primitives::device_put_p().name().unwrap(), "device_put");
}
