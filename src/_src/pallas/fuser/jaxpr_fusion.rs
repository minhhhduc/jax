//! Source translation of `jax/_src/pallas/fuser/jaxpr_fusion.py`
//! (`FuseOptions` and ref-argument rejection).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuseOptions {
    pub resolve_fusion_dtypes: bool,
    pub debug: bool,
    pub strict_mode: bool,
}

impl Default for FuseOptions {
    fn default() -> Self {
        Self {
            resolve_fusion_dtypes: true,
            debug: false,
            strict_mode: true,
        }
    }
}

/// Rejects passing a `Ref` directly as an argument to a fused function.
pub fn reject_ref_arg(func_src_info: &str, ref_repr: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!(
            "Fused function {func_src_info} was passed an argument of type {ref_repr}.  Fused functions cannot take Refs as arguments -- they must close over such Refs, instead."
        ),
    ))
}
