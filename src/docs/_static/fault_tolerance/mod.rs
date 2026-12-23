//! Frontend contracts for the fault-tolerance documentation examples.
//!
//! The examples intentionally delegate collectives and device execution to JAX/XLA; these
//! Rust mappings preserve only their runtime configuration and native-boundary descriptors.

pub mod cancel_collectives;
pub mod collectives;
pub mod data_parallelism;
pub mod data_parallelism_with_recovery;
pub mod dont_fail;
pub mod live_devices;
pub mod while_loop;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcessArgs {
    pub process_id: i32,
    pub num_processes: i32,
}

impl Default for ProcessArgs {
    fn default() -> Self {
        Self { process_id: -1, num_processes: -1 }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributedInit {
    pub coordinator_address: &'static str,
    pub process_id: i32,
    pub num_processes: i32,
    pub local_device_ids: Vec<i32>,
    pub heartbeat_timeout_seconds: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeEnvironment {
    pub xla_flags: &'static str,
    pub abort_collectives_on_failure: bool,
    pub use_tfrt_gpu_client: bool,
    pub recoverability: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DemoContract {
    pub environment: RuntimeEnvironment,
    pub initialization: DistributedInit,
    pub infinite_loop: bool,
}

pub fn demo_contract(
    xla_flags: &'static str,
    abort_collectives_on_failure: bool,
    use_tfrt_gpu_client: bool,
    recoverability: bool,
    coordinator_address: &'static str,
    args: ProcessArgs,
    heartbeat_timeout_seconds: u64,
) -> DemoContract {
    DemoContract {
        environment: RuntimeEnvironment {
            xla_flags,
            abort_collectives_on_failure,
            use_tfrt_gpu_client,
            recoverability,
        },
        initialization: DistributedInit {
            coordinator_address,
            process_id: args.process_id,
            num_processes: args.num_processes,
            local_device_ids: vec![args.process_id],
            heartbeat_timeout_seconds,
        },
        infinite_loop: true,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceRef {
    pub id: i32,
    pub process_index: i32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeshDescriptor {
    pub shape: Vec<usize>,
    pub axis_names: Vec<&'static str>,
    pub devices: Vec<i32>,
}

pub fn mesh(devices: &[DeviceRef]) -> MeshDescriptor {
    MeshDescriptor {
        shape: vec![devices.len()],
        axis_names: vec!["i"],
        devices: devices.iter().map(|device| device.id).collect(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PartitionSpec {
    Replicated,
    Axis(&'static str),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlacementDescriptor {
    pub shape: Vec<usize>,
    pub mesh: MeshDescriptor,
    pub partition: PartitionSpec,
    pub addressable_devices: Vec<i32>,
}

pub fn placement(
    shape: &[usize],
    devices: &[DeviceRef],
    partition: PartitionSpec,
    process_index: i32,
) -> PlacementDescriptor {
    PlacementDescriptor {
        shape: shape.to_vec(),
        mesh: mesh(devices),
        partition,
        addressable_devices: devices
            .iter()
            .filter(|device| device.process_index == process_index)
            .map(|device| device.id)
            .collect(),
    }
}
