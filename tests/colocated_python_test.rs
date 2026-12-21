//! Port of core cases from `jax/tests/colocated_python_test.py`.
use jax::experimental::colocated_python::api::{colocated_cpu_device_ids, DeviceInfo};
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

#[test]
fn colocated_cpu_device_contracts_preserve_order_and_source_errors() {
    let accelerators = [
        DeviceInfo::new(7, "gpu", 100),
        DeviceInfo::new(3, "gpu", 200),
    ];
    let inventory = [
        DeviceInfo::new(11, "cpu", 100),
        DeviceInfo::new(12, "cpu", 200),
    ];
    assert_eq!(
        colocated_cpu_device_ids(&accelerators, &inventory).unwrap(),
        vec![11, 12]
    );
    let cpu = [DeviceInfo::new(5, "cpu", 300)];
    assert_eq!(colocated_cpu_device_ids(&cpu, &[]).unwrap(), vec![5]);
    assert!(colocated_cpu_device_ids(&accelerators, &[]).is_err());

    let ambiguous = [
        DeviceInfo::new(11, "cpu", 100),
        DeviceInfo::new(12, "cpu", 100),
    ];
    assert!(colocated_cpu_device_ids(&accelerators[..1], &ambiguous).is_err());
    let missing = [DeviceInfo::new(3, "gpu", 999)];
    assert!(colocated_cpu_device_ids(&missing, &inventory).is_err());
}
