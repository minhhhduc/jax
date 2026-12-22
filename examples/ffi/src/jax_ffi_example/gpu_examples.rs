//! Frontend contract for `gpu_examples.py`; the CUDA state handler stays native.

use std::collections::BTreeMap;

use jax::_src::dtypes::DType;

use super::{make_call, register_targets, ArraySpec, FfiExampleCall};

pub const REGISTRATIONS: &[&str] = &["state"];

pub fn register() {
    register_targets(REGISTRATIONS, "CUDA");
}

pub fn read_state() -> Result<FfiExampleCall, jax::_src::core::CoreIrError> {
    make_call(
        "state",
        "CUDA",
        0,
        1,
        None,
        Vec::new(),
        BTreeMap::new(),
        vec![ArraySpec::new([], DType::Int32)],
    )
}
