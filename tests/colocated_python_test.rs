//! Port of core cases from `jax/tests/colocated_python_test.py`.
use jax::experimental::colocated_python::api::{colocated_cpu_device_ids, DeviceInfo};
use jax::experimental::colocated_python::func::{
    OutputSpecsFn, Specialization, SpecializationUpdate,
};
use jax::experimental::colocated_python::ColocatedSpec;
use jax::experimental::colocated_python::obj::InstanceRegistry;
use std::collections::BTreeSet;
use std::sync::Arc;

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

#[test]
fn colocated_specialization_update_rejects_duplicate_contract_fields() {
    let initial = Specialization::default();
    let specialization = initial
        .update(SpecializationUpdate {
            in_specs_leaves: Some(Vec::new()),
            devices: Some(vec![2, 5]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(specialization.devices, Some(vec![2, 5]));
    assert!(specialization
        .update(SpecializationUpdate {
            in_specs_leaves: Some(Vec::new()),
            ..Default::default()
        })
        .err()
        .unwrap()
        .to_string()
        .contains("in_specs already specified"));
    assert!(specialization
        .update(SpecializationUpdate {
            devices: Some(vec![7]),
            ..Default::default()
        })
        .err()
        .unwrap()
        .to_string()
        .contains("devices already specified"));

    let callback: OutputSpecsFn = Arc::new(|specs| Ok(specs.to_vec()));
    let with_callback = Specialization::default()
        .update(SpecializationUpdate {
            out_specs_fn: Some(callback.clone()),
            ..Default::default()
        })
        .unwrap();
    assert!(with_callback
        .update(SpecializationUpdate {
            out_specs_fn: Some(callback),
            ..Default::default()
        })
        .err()
        .unwrap()
        .to_string()
        .contains("out_specs_fn already specified"));
}
