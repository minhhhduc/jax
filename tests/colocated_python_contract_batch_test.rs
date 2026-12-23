use jax::experimental::colocated_python::api::{
    colocated_cpu_mesh, fallback_cpu_device_ids, CpuMesh, DeviceInfo, ProcessDeviceInfo,
};
use jax::experimental::colocated_python::func::{
    get_prng_key_info, infer_devices_from_args, is_prng_key_dtype, ArraySpec,
    ColocatedCallableContract, FunctionInfo, SpecializationContract,
};
use jax::experimental::colocated_python::func_backend::ResultStore;
use jax::experimental::colocated_python::obj::{
    update_instance_devices, InstanceRegistry, SINGLETON_INSTANCE_REGISTRY,
};
use jax::experimental::colocated_python::obj_backend::{ConsumableRef, ObjectStore};
use jax::experimental::colocated_python::serialization::{
    deserialize_specs_contract, serialize_specs_contract,
};
use jax::experimental::colocated_python::ColocatedCallDescriptor;
use std::sync::Arc;

#[test]
fn api_contracts_preserve_mesh_shape_and_cpu_order() {
    let mesh = CpuMesh::new(["x", "y"], [2, 1], [7, 8]);
    let devices = [
        DeviceInfo::new(7, "gpu", 100),
        DeviceInfo::new(8, "gpu", 200),
    ];
    let inventory = [
        DeviceInfo::new(11, "cpu", 100),
        DeviceInfo::new(12, "cpu", 200),
    ];
    let cpu_mesh = colocated_cpu_mesh(&mesh, &devices, &inventory).unwrap();
    assert_eq!(cpu_mesh.axis_sizes, vec![2, 1]);
    assert_eq!(cpu_mesh.device_ids, vec![11, 12]);

    let local = [
        ProcessDeviceInfo::new(9, 0, "gpu"),
        ProcessDeviceInfo::new(10, 0, "gpu"),
    ];
    let cpus = [
        ProcessDeviceInfo::new(1, 0, "cpu"),
        ProcessDeviceInfo::new(2, 0, "cpu"),
    ];
    assert_eq!(fallback_cpu_device_ids(&local, &cpus).unwrap(), vec![1, 2]);
    assert!(CpuMesh::new(["x"], [2], [1]).validate().is_err());
}

#[test]
fn function_contracts_validate_specialization_and_prng_metadata() {
    let key = ArraySpec::new([2], "key<threefry2x32>", [1, 2]);
    let value = ArraySpec::new([2], "f32", [1, 2]);
    assert!(is_prng_key_dtype(&key.dtype));
    assert_eq!(get_prng_key_info(&[key.clone(), value.clone()]).unwrap()[&0], "threefry2x32");
    assert_eq!(infer_devices_from_args(&[key, value]).unwrap(), Some(vec![1, 2]));
    assert!(infer_devices_from_args(&[
        ArraySpec::new([1], "f32", [1]),
        ArraySpec::new([1], "f32", [2]),
    ])
    .is_err());

    let contract = ColocatedCallableContract::new(
        FunctionInfo::new("f", Some("module:f"), Some("(x)")),
        SpecializationContract {
            has_input_specs: true,
            has_output_specs: true,
            device_ids: vec![1, 2],
        },
    )
    .unwrap();
    assert_eq!(contract.info.name, "f");
    assert!(ColocatedCallableContract::new(
        FunctionInfo::new("", None::<&str>, None::<&str>),
        contract.specialization,
    )
    .is_err());
}

#[test]
fn backend_and_instance_contracts_preserve_lifecycle() {
    let results = ResultStore::new();
    results.push(4, [8, 9]).unwrap();
    assert!(results.contains(4));
    assert_eq!(results.len(), 1);
    assert_eq!(results.pop(4).unwrap(), vec![8, 9]);

    let registry = InstanceRegistry::new();
    let uid = registry.new_instance();
    registry.update_devices(uid, [3, 4]).unwrap();
    assert_eq!(registry.devices(uid).unwrap().len(), 2);
    assert_eq!(registry.pop_instance(uid).unwrap().len(), 2);

    let singleton_uid = SINGLETON_INSTANCE_REGISTRY.new_instance();
    update_instance_devices(singleton_uid, [5]).unwrap();
    assert_eq!(SINGLETON_INSTANCE_REGISTRY.devices(singleton_uid).unwrap(), [5].into());

    let reference = ConsumableRef::new(String::from("value"));
    let held = reference.consume().unwrap();
    assert_eq!(&*held, "value");
    drop(held);
    assert!(reference.consume().is_none());
    assert!(ConsumableRef::<String>::expired().is_expired());

    let store = ObjectStore::<String>::new();
    assert_eq!(&*store.get_or_create(1, || Ok(Arc::new("ok".into()))).unwrap(), "ok");
    assert!(store.contains(1));
    store.clear();
    assert!(!store.contains(1));
}

#[test]
fn serialization_and_call_descriptor_roundtrip_contracts() {
    let payload = serialize_specs_contract(
        3,
        &[ArraySpec::new([2, 3], "f32", [4, 5])],
        &[4, 5],
    )
    .unwrap();
    let decoded = deserialize_specs_contract(&payload).unwrap();
    assert_eq!(decoded.treedef_nodes, 3);
    assert_eq!(decoded.specs[0].dtype, "f32");
    assert_eq!(decoded.device_ids, vec![4, 5]);

    let descriptor = ColocatedCallDescriptor::new("f", 1, 1, [4, 5]);
    assert!(descriptor.validate().is_ok());
    assert!(ColocatedCallDescriptor::new("f", 1, 1, [4, 4])
        .validate()
        .is_err());
}
