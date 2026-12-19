//! Source translation of `jax/experimental/pallas/ops/tpu/flash_attention.py`
//! (constants and `BlockSizes` validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "flash_attention";
pub const DEFAULT_MASK_VALUE: f32 = -0.7 * f32::MAX;
pub const NUM_LANES: usize = 128;
pub const NUM_SUBLANES: usize = 8;

fn verify_major_minor(
    prefix: &str,
    suffix: &str,
    major: usize,
    minor: usize,
) -> Result<(), CoreIrError> {
    if minor > major {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("{prefix}{suffix}={minor} should be smaller than {prefix}_major{suffix}={major}"),
        )));
    }
    if minor == 0 || !major.is_multiple_of(minor) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("{prefix}{suffix}={minor} should divide {prefix}_major{suffix}={major}"),
        )));
    }
    Ok(())
}

/// Exact translation of `BlockSizes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSizes {
    pub block_q: usize,
    pub block_k_major: usize,
    pub block_k: usize,
    pub block_b: usize,
    pub block_q_major_dkv: Option<usize>,
    pub block_k_major_dkv: Option<usize>,
    pub block_k_dkv: Option<usize>,
    pub block_q_dkv: Option<usize>,
    pub block_k_major_dq: Option<usize>,
    pub block_k_dq: Option<usize>,
    pub block_q_dq: Option<usize>,
}

impl BlockSizes {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        verify_major_minor("block_k", "", self.block_k_major, self.block_k)?;
        if let (Some(maj), Some(min)) = (self.block_q_major_dkv, self.block_q_dkv) {
            verify_major_minor("block_q", "_dkv", maj, min)?;
        }
        if let (Some(maj), Some(min)) = (self.block_k_major_dkv, self.block_k_dkv) {
            verify_major_minor("block_k", "_dkv", maj, min)?;
        }
        if let (Some(maj), Some(min)) = (self.block_k_major_dq, self.block_k_dq) {
            verify_major_minor("block_k", "_dq", maj, min)?;
        }
        Ok(())
    }

    pub fn has_backward_blocks(&self) -> bool {
        self.block_q_major_dkv.is_some()
            && self.block_k_major_dkv.is_some()
            && self.block_k_dkv.is_some()
            && self.block_q_dkv.is_some()
            && self.block_k_major_dq.is_some()
            && self.block_k_dq.is_some()
            && self.block_q_dq.is_some()
    }
}
