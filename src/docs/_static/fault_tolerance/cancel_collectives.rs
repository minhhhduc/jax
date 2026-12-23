//! Contract from `cancel_collectives.py`.

use super::{demo_contract, DemoContract, ProcessArgs};

pub const XLA_FLAGS: &str = "--xla_gpu_nccl_terminate_on_error=false --xla_gpu_nccl_async_execution=true --xla_gpu_nccl_blocking_communicators=false";

pub fn main_contract(args: ProcessArgs) -> DemoContract {
    demo_contract(XLA_FLAGS, true, true, true, "localhost:9000", args, 10)
}
