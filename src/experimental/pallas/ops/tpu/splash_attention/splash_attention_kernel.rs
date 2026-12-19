//! Source translation of `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py`
//! (constants, `SegmentIds`, and `get_kernel_name`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "splash_attention_kernel";
pub const DEFAULT_MASK_VALUE: f32 = -0.7 * f32::MAX;
pub const NUM_LANES: usize = 128;
pub const NUM_SUBLANES: usize = 8;

/// Returns a unique name for all SplashAttention kernel variants.
pub fn get_kernel_name(
    is_mqa: bool,
    save_residuals: bool,
    is_segmented: bool,
    phase: &str,
) -> Result<String, CoreIrError> {
    if !matches!(phase, "dq" | "dkv" | "fwd") {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            format!("phase must be 'dq', 'dkv', or 'fwd', got {phase:?}"),
        )));
    }
    if save_residuals && phase != "fwd" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "Saving residuals is supported only for the fwd phase.",
        )));
    }
    let residuals = if save_residuals {
        "_residuals"
    } else {
        "_no_residuals"
    };
    let attention_type = if is_mqa { "mqa" } else { "mha" };
    let segments = if is_segmented { "_segmented" } else { "" };
    Ok(format!("splash_{attention_type}_{phase}{segments}{residuals}"))
}
