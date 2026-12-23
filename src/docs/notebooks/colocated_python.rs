//! Contract facade for `docs/notebooks/colocated-python.ipynb`.

pub use crate::experimental::colocated_python::api::{
    colocated_cpu_devices, colocated_cpu_mesh, fallback_cpu_device_ids, CpuMesh, DeviceInfo,
    ProcessDeviceInfo,
};
pub use crate::experimental::colocated_python::func::{
    get_prng_key_info, infer_devices_from_args, is_prng_key_dtype, ArraySpec,
    ColocatedCallableContract, FunctionInfo, Specialization, SpecializationContract,
};
pub use crate::experimental::colocated_python::func_backend::ResultStore;
pub use crate::experimental::colocated_python::obj::{
    update_instance_devices, InstanceRegistry, SINGLETON_INSTANCE_REGISTRY,
};
pub use crate::experimental::colocated_python::obj_backend::{ConsumableRef, ObjectStore};
pub use crate::experimental::colocated_python::serialization::{
    deserialize_specs_contract, serialize_specs_contract,
};
pub use crate::experimental::colocated_python::{ColocatedCallDescriptor, ColocatedSpec};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "colocated_cpu_devices", "colocated_python", "specialize", "colocated_python_class",
    "block_until_ready",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub cpu_device_mapping: bool,
    pub specialization_specs: bool,
    pub object_lifecycle: bool,
    pub serialization: bool,
    pub asynchronous_calls: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        cpu_device_mapping: true,
        specialization_specs: true,
        object_lifecycle: true,
        serialization: true,
        asynchronous_calls: true,
    }
}
