//! Contract from `while_loop.py`.

use super::{demo_contract, DemoContract, ProcessArgs};

pub fn main_contract(args: ProcessArgs) -> DemoContract {
    demo_contract("", false, false, false, "localhost:9000", args, 10)
}
