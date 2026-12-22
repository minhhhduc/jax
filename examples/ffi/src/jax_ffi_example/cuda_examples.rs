//! Frontend contract for `cuda_examples.py`; CUDA handlers remain native.

use std::collections::BTreeMap;

use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;

use super::{make_call, register_targets, value_error, ArraySpec, Attribute, FfiExampleCall};

pub const REGISTRATIONS: &[&str] = &["foo-fwd", "foo-bwd"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FooResidual {
    pub a: ArraySpec,
    pub b_plus_1: ArraySpec,
}

pub fn register() {
    register_targets(REGISTRATIONS, "CUDA");
}

fn validate_pair(a: &ArraySpec, b: &ArraySpec) -> Result<(), CoreIrError> {
    if a.dtype != DType::Float32 || b.dtype != DType::Float32 || a.shape != b.shape {
        return Err(value_error("foo expects same-shaped float32 arrays"));
    }
    Ok(())
}

fn element_count(shape: &[usize]) -> Result<u64, CoreIrError> {
    shape.iter().try_fold(1_u64, |n, &dim| {
        n.checked_mul(dim as u64).ok_or_else(|| value_error("array size exceeds uint64"))
    })
}

pub fn foo_fwd(a: &ArraySpec, b: &ArraySpec) -> Result<(FfiExampleCall, FooResidual), CoreIrError> {
    validate_pair(a, b)?;
    let mut attributes = BTreeMap::new();
    attributes.insert("n".to_owned(), Attribute::U64(element_count(&a.shape)?));
    let call = make_call("foo-fwd", "CUDA", 2, 2, None, Vec::new(), attributes, vec![a.clone(), a.clone()])?;
    Ok((call, FooResidual { a: a.clone(), b_plus_1: a.clone() }))
}

pub fn foo_bwd(residual: &FooResidual, c_grad: &ArraySpec) -> Result<FfiExampleCall, CoreIrError> {
    validate_pair(&residual.a, &residual.b_plus_1)?;
    validate_pair(&residual.a, c_grad)?;
    let mut attributes = BTreeMap::new();
    attributes.insert("n".to_owned(), Attribute::U64(element_count(&residual.a.shape)?));
    make_call(
        "foo-bwd",
        "CUDA",
        3,
        2,
        None,
        Vec::new(),
        attributes,
        vec![residual.a.clone(), residual.a.clone()],
    )
}

pub fn foo(a: &ArraySpec, b: &ArraySpec) -> Result<FfiExampleCall, CoreIrError> {
    foo_fwd(a, b).map(|(call, _)| call)
}
