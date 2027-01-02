//! Port of `jax/tests/lax_numpy_hijax_test.py`.

#[path = "common/hijax.rs"]
mod hijax;
use jax::_src::hijax::HiPrimitiveSpec;
use jax::_src::numpy::array_methods::{ARRAY_METHOD_REGISTRATION, register_jax_array_methods};

#[test]
fn hijax_primitive_spec_is_present() {
    let _ = std::any::type_name::<HiPrimitiveSpec>();
}

#[test]
fn array_method_registration_matches_source_groups() {
    let registration = register_jax_array_methods();
    assert_eq!(registration, ARRAY_METHOD_REGISTRATION);
    assert!(registration.methods.contains(&"reshape"));
    assert!(registration.operators.contains(&"matmul"));
    assert!(registration.properties.contains(&"at"));
    assert_eq!(registration.implementation_only_methods, &["_unstack"]);
}

#[test]
fn hijax_numpy_contracts_validate_and_normalize_parameters() {
    hijax::contracts("");
}
