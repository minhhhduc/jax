//! Contract descriptors for the control-flow conversion tests.

use crate::_src::core::CoreIrError;

use super::flax_models::{unsupported, value_error};

pub const TEST_CLASS: &str = "ControlFlowOpsTest";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlFlowOp { Cond, While, Scan }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ControlFlowCase {
    pub op: ControlFlowOp,
    pub custom_rule: bool,
    pub transform: Option<&'static str>,
}

pub const CASES: &[ControlFlowCase] = &[
    ControlFlowCase { op: ControlFlowOp::Cond, custom_rule: false, transform: None },
    ControlFlowCase { op: ControlFlowOp::Cond, custom_rule: true, transform: Some("grad_vmap") },
    ControlFlowCase { op: ControlFlowOp::While, custom_rule: true, transform: Some("jvp_vmap") },
    ControlFlowCase { op: ControlFlowOp::Scan, custom_rule: true, transform: Some("grad_vmap") },
];

pub fn validate_transform(transform: Option<&str>) -> Result<(), CoreIrError> {
    match transform {
        None | Some("jit") | Some("jvp") | Some("grad") | Some("vmap") |
        Some("jvp_vmap") | Some("grad_vmap") => Ok(()),
        Some(value) => Err(value_error(format!("unknown transform: {value}"))),
    }
}

pub fn run_runtime() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.control_flow_ops_test TensorFlow runtime"))
}
