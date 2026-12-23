//! Contract from `collectives.py`.

use super::{demo_contract, DemoContract, ProcessArgs};

pub const XLA_FLAGS: &str = "--xla_gpu_nccl_terminate_on_error=false";

pub fn main_contract(args: ProcessArgs) -> DemoContract {
    demo_contract(XLA_FLAGS, false, false, true, "localhost:9000", args, 10)
}
