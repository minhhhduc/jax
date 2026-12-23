//! Frontend contracts from `data_parallelism_with_recovery.py`; collectives remain native.

use super::{demo_contract, placement, DemoContract, DeviceRef, PartitionSpec, PlacementDescriptor, ProcessArgs};

pub const XLA_FLAGS: &str = "--xla_gpu_nccl_terminate_on_error=false --xla_gpu_nccl_async_execution=true --xla_gpu_nccl_blocking_communicators=false";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CollectiveDescriptor {
    pub operation: &'static str,
    pub axis: &'static str,
    pub tiled: bool,
    pub from_device: Option<i32>,
    pub to_device: Option<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingPlan {
    pub random_seed: u64,
    pub sample_count: usize,
    pub learning_rate: f64,
    pub device_batch_size: usize,
}

pub const TRAINING_PLAN: TrainingPlan = TrainingPlan {
    random_seed: 42,
    sample_count: 600,
    learning_rate: 1e-6,
    device_batch_size: 10,
};

pub fn main_contract(args: ProcessArgs) -> DemoContract {
    demo_contract(XLA_FLAGS, true, true, true, "localhost:8000", args, 10)
}

pub fn replicated(shape: &[usize], devices: &[DeviceRef], process_index: i32) -> PlacementDescriptor {
    placement(shape, devices, PartitionSpec::Replicated, process_index)
}

pub fn sharded(shape: &[usize], devices: &[DeviceRef], process_index: i32) -> PlacementDescriptor {
    placement(shape, devices, PartitionSpec::Axis("i"), process_index)
}

pub fn send_contract(from_device: i32, to_device: i32) -> CollectiveDescriptor {
    CollectiveDescriptor { operation: "psum", axis: "i", tiled: false, from_device: Some(from_device), to_device: Some(to_device) }
}

pub fn recv_contract(from_device: i32, local_device: i32) -> CollectiveDescriptor {
    CollectiveDescriptor { operation: "psum", axis: "i", tiled: false, from_device: Some(from_device), to_device: Some(local_device) }
}

pub fn allgather_contract(devices: &[DeviceRef]) -> CollectiveDescriptor {
    let _ = devices;
    CollectiveDescriptor { operation: "all_gather", axis: "i", tiled: true, from_device: None, to_device: None }
}
