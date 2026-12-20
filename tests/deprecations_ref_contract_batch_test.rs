use jax::_src::deprecations;
use jax::_src::r#ref::new_ref;

#[test]
fn deprecations_ref_contract_batch_preserves_registry_and_mutation_rules() {
    let reference = new_ref(7_i32, None, None, false).unwrap();
    assert_eq!(reference.get(), 7);
    reference.set(11);
    assert_eq!(reference.get(), 11);
    assert!(new_ref(0_i32, None, Some("unsupported"), false).is_err());

    let id = "rust-jax-contract-batch-deprecation";
    deprecations::register(id);
    assert!(!deprecations::is_accelerated(id).unwrap());
    deprecations::accelerate(id).unwrap();
    assert!(deprecations::is_accelerated(id).unwrap());
    deprecations::unregister(id).unwrap();
    assert!(deprecations::is_accelerated(id).is_err());
}
