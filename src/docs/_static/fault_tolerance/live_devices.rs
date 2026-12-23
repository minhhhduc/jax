//! Frontend contracts from `live_devices.py`; device execution remains native.

use super::{demo_contract, mesh, DemoContract, DeviceRef, MeshDescriptor, ProcessArgs};

pub const XLA_FLAGS: &str = "--xla_gpu_nccl_terminate_on_error=false --xla_gpu_nccl_async_execution=true --xla_gpu_nccl_blocking_communicators=false";

pub fn main_contract(args: ProcessArgs) -> DemoContract {
    demo_contract(XLA_FLAGS, true, true, true, "localhost:9000", args, 10)
}

pub fn live_mesh(devices: &[DeviceRef]) -> MeshDescriptor {
    mesh(devices)
}
