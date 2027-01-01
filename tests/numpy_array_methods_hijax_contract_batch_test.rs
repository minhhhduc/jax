#[path = "common/hijax.rs"]
mod hijax;
use jax::_src::numpy::array_methods::register_jax_array_methods;

#[test]
fn array_method_registration_and_hijax_descriptors_match_source() {
    let registration = register_jax_array_methods();
    registration.validate().unwrap();
    assert!(registration.operators.contains(&"matmul"));
    assert!(registration.methods.contains(&"searchsorted"));
    assert!(registration.properties.contains(&"at"));
    assert_eq!(registration.implementation_only_methods, &["_unstack"]);

    hijax::contracts("batched_");
}
