//! Source translation of `jax/experimental/mosaic/gpu/wgmma.py` validation helpers.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MIN_SM_ARCH: &str = "sm_90a";

/// Validates `m`, `n`, and `is_signed` matching `WGMMAAccumulator.zero`.
pub fn validate_wgmma_zero_args(
    m: usize,
    n: usize,
    is_signed: Option<bool>,
) -> Result<(), CoreIrError> {
    if !m.is_multiple_of(64) || !n.is_multiple_of(8) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("WGMMA requires m and n to be multiples of 64 and 8, got {m} and {n}"),
        )));
    }
    if is_signed == Some(false) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "PTX does not support unsigned WGMMA accumulators",
        )));
    }
    Ok(())
}
