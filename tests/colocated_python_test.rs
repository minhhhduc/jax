//! Port of core cases from `jax/tests/colocated_python_test.py`.
use jax::experimental::colocated_python::api::{colocated_cpu_device_ids, DeviceInfo};
use jax::experimental::colocated_python::func::{
    OutputSpecsFn, Specialization, SpecializationUpdate,
};
use jax::experimental::colocated_python::func_backend::ResultStore;
use jax::experimental::colocated_python::obj_backend::{ConsumableRef, ObjectStore};
use jax::experimental::colocated_python::serialization::{
    lookup_cpu_device_id, with_deserialization_lock, with_deserialization_state,
    with_serialization_state, CommonObjectHandle,
};
use jax::experimental::colocated_python::ColocatedSpec;
use jax::experimental::colocated_python::obj::InstanceRegistry;
use jax::_src::core::{SourceError, SourceErrorClass};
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

#[test]
fn colocated_backend_stores_preserve_single_use_and_initialization_contracts() {
    let results = ResultStore::new();
    results.push(9, [4, 8]).unwrap();
    assert_eq!(results.pop(9).unwrap(), vec![4, 8]);
    assert!(results.push(9, [1]).is_ok());
    assert!(results.push(9, [2]).is_err());
    assert!(results.pop(99).is_err());

    let reference = ConsumableRef::new(String::from("backend-object"));
    let held = reference.consume().unwrap();
    assert_eq!(&*held, "backend-object");
    assert_eq!(reference.consume().as_deref().map(String::as_str), Some("backend-object"));
    drop(held);
    assert!(reference.consume().is_none());

    let store = ObjectStore::<String>::new();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let first_calls = calls.clone();
    assert_eq!(
        &*store
            .get_or_create(7, move || {
                first_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(Arc::new(String::from("initialized")))
            })
            .unwrap(),
        "initialized"
    );
    assert_eq!(
        &*store
            .get_or_create(7, || Ok(Arc::new(String::from("must-not-run"))))
            .unwrap(),
        "initialized"
    );
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let failing = ObjectStore::<String>::new();
    let first_error = failing
        .get_or_create(8, || {
            Err(SourceError::new(SourceErrorClass::RuntimeError, "init failed"))
        })
        .err()
        .unwrap();
    let second_error = failing
        .get_or_create(8, || Ok(Arc::new(String::from("must-not-run"))))
        .err()
        .unwrap();
    assert_eq!(first_error.class(), SourceErrorClass::RuntimeError);
    assert_eq!(second_error.message, "init failed");
}

#[test]
fn colocated_serialization_frontend_contracts_preserve_common_objects_and_cpu_ids() {
    with_serialization_state(|state| {
        assert_eq!(state.reduce_key("mesh"), CommonObjectHandle::New(0));
        assert_eq!(state.reduce_key("mesh"), CommonObjectHandle::Existing(0));
        assert_eq!(state.reduce_key("devices"), CommonObjectHandle::New(1));
    });

    with_deserialization_lock(|| {
        with_deserialization_state(|state| {
            state.remember_new(0, "mesh-value").unwrap();
            assert_eq!(state.existing(0).unwrap(), "mesh-value");
            assert!(state.existing(1).is_err());
            assert!(state.remember_new(2, "out-of-order").is_err());
        });
    });

    let cpu_ids = BTreeSet::from([3, 7]);
    assert_eq!(lookup_cpu_device_id(&cpu_ids, 7).unwrap(), 7);
    assert!(lookup_cpu_device_id(&cpu_ids, 9)
        .unwrap_err()
        .message
        .contains("only CPU devices"));
}
