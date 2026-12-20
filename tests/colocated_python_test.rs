//! Port of core cases from `jax/tests/colocated_python_test.py`.
use jax::experimental::colocated_python::ColocatedSpec;
use jax::experimental::colocated_python::obj::InstanceRegistry;
use std::collections::BTreeSet;

#[test]
fn colocated_spec_constructor() {
    let spec = ColocatedSpec::new("worker", 4);
    assert_eq!(spec.name, "worker");
    assert_eq!(spec.num_devices, 4);
}

#[test]
fn colocated_instance_registry_tracks_and_pops_devices() {
    let registry = InstanceRegistry::new();
    let uid = registry.new_instance();
    assert_ne!(uid, registry.new_instance());
    registry.update_devices(uid, [2, 5]).unwrap();
    registry.update_devices(uid, [5, 8]).unwrap();
    assert_eq!(
        registry.pop_instance(uid).unwrap(),
        BTreeSet::from([2, 5, 8])
    );
    assert!(registry.pop_instance(uid).is_err());
    registry.cache_clear();
}
