//! Frontend contract for `rms_norm.py`; RMS kernels and autodiff stay native.

use std::collections::BTreeMap;

use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;

use super::{make_call_default, register_targets_default, value_error, ArraySpec, Attribute, FfiExampleCall};

pub const REGISTRATIONS: &[&str] = &["rms_norm", "rms_norm_fwd", "rms_norm_bwd"];
pub const NONDIFF_ARGNUMS: &[usize] = &[1];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmsNormResidual {
    pub res: ArraySpec,
    pub x: ArraySpec,
}

pub fn register() {
    register_targets_default(REGISTRATIONS);
}

fn validate_input(x: &ArraySpec) -> Result<(), CoreIrError> {
    if !matches!(x.dtype, DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128) {
        return Err(value_error("RmsNorm input has unsupported dtype"));
    }
    if x.shape.is_empty() {
        return Err(value_error("RmsNorm input must have a last dimension"));
    }
    Ok(())
}

fn eps_attribute(eps: f64) -> Attribute {
    Attribute::F32(eps as f32)
}

pub fn rms_norm(x: &ArraySpec, eps: f64) -> Result<FfiExampleCall, CoreIrError> {
    validate_input(x)?;
    let mut attributes = BTreeMap::new();
    attributes.insert("eps".to_owned(), eps_attribute(eps));
    make_call_default("rms_norm", 1, 1, Some("broadcast_all"), Vec::new(), attributes, vec![x.clone()])
}

pub fn rms_norm_fwd(x: &ArraySpec, eps: f64) -> Result<(FfiExampleCall, RmsNormResidual), CoreIrError> {
    validate_input(x)?;
    let mut attributes = BTreeMap::new();
    attributes.insert("eps".to_owned(), eps_attribute(eps));
    let res = x.without_last_dim();
    let call = make_call_default(
        "rms_norm_fwd",
        1,
        2,
        Some("broadcast_all"),
        Vec::new(),
        attributes,
        vec![x.clone(), res.clone()],
    )?;
    Ok((call, RmsNormResidual { res, x: x.clone() }))
}

pub fn rms_norm_bwd(
    _eps: f64,
    residual: &RmsNormResidual,
    ct: &ArraySpec,
) -> Result<FfiExampleCall, CoreIrError> {
    if residual.x != *ct || residual.res != ct.without_last_dim() {
        return Err(value_error("RmsNorm backward residual and cotangent shapes do not match"));
    }
    make_call_default(
        "rms_norm_bwd",
        3,
        1,
        Some("broadcast_all"),
        Vec::new(),
        BTreeMap::new(),
        vec![ct.clone()],
    )
}
