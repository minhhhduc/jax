//! Frontend contracts from `data_parallelism.py`; numerical work stays native.

use super::{demo_contract, placement, DemoContract, DeviceRef, PartitionSpec, PlacementDescriptor, ProcessArgs};

pub const XLA_FLAGS: &str = "--xla_gpu_nccl_terminate_on_error=false --xla_gpu_nccl_async_execution=true --xla_gpu_nccl_blocking_communicators=false";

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
