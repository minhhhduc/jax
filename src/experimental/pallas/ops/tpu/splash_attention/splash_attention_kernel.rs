//! Source translation of `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py`
//! (constants, `SegmentIds`, and `get_kernel_name`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "splash_attention_kernel";
pub const DEFAULT_MASK_VALUE: f32 = -0.7 * f32::MAX;
pub const NUM_LANES: usize = 128;
pub const NUM_SUBLANES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum QKVLayout {
    HeadDimMinor = 1,
    SeqMinor = 2,
}

pub fn from_head_minor<T: Clone>(
    values: &[T],
    layout: QKVLayout,
) -> Result<Vec<T>, CoreIrError> {
    if matches!(layout, QKVLayout::HeadDimMinor) {
        return Ok(values.to_vec());
    }
    if values.len() < 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::IndexError,
            "QKV layout conversion requires at least two dimensions",
        )));
    }
    let mut result = values[..values.len() - 2].to_vec();
    result.push(values[values.len() - 1].clone());
    result.push(values[values.len() - 2].clone());
    Ok(result)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentIds {
    pub q: Vec<i32>,
    pub kv: Vec<i32>,
}

impl SegmentIds {
    pub fn new(q: impl IntoIterator<Item = i32>, kv: impl IntoIterator<Item = i32>) -> Self {
        Self {
            q: q.into_iter().collect(),
            kv: kv.into_iter().collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSizes {
    pub block_q: usize,
    pub block_kv: usize,
    pub block_kv_compute: Option<usize>,
    pub block_q_dkv: Option<usize>,
    pub block_kv_dkv: Option<usize>,
    pub block_kv_dkv_compute: Option<usize>,
    pub block_q_dq: Option<usize>,
    pub block_kv_dq: Option<usize>,
    pub use_fused_bwd_kernel: bool,
    pub q_layout: QKVLayout,
    pub k_layout: QKVLayout,
    pub v_layout: QKVLayout,
}

impl BlockSizes {
    pub fn get_default() -> Self {
        Self {
            block_q: 128,
            block_kv: 128,
            block_kv_compute: Some(128),
            block_q_dkv: Some(128),
            block_kv_dkv: Some(128),
            block_kv_dkv_compute: Some(128),
            block_q_dq: Some(128),
            block_kv_dq: Some(128),
            use_fused_bwd_kernel: false,
            q_layout: QKVLayout::HeadDimMinor,
            k_layout: QKVLayout::HeadDimMinor,
            v_layout: QKVLayout::HeadDimMinor,
        }
    }

    pub fn normalized(&self) -> Result<Self, CoreIrError> {
        if self.block_q == 0 || self.block_kv == 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "block_q and block_kv must be positive",
            )));
        }
        if self.use_fused_bwd_kernel
            && (self.block_q_dq.is_some() || self.block_kv_dq.is_some())
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Block sizes for dq kernel are not needed with a fused kernel.",
            )));
        }
        let mut normalized = *self;
        normalized.block_kv_compute.get_or_insert(self.block_kv);
        if let (None, Some(block_kv_dkv)) =
            (normalized.block_kv_dkv_compute, normalized.block_kv_dkv)
        {
            normalized.block_kv_dkv_compute = Some(block_kv_dkv);
        }
        for block in [
            normalized.block_kv_compute,
            normalized.block_q_dkv,
            normalized.block_kv_dkv,
            normalized.block_kv_dkv_compute,
            normalized.block_q_dq,
            normalized.block_kv_dq,
        ] {
            if block == Some(0) {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "Splash attention block sizes must be positive",
                )));
            }
        }
        Ok(normalized)
    }

    pub fn has_backward_blocks(&self) -> bool {
        let backward = [self.block_q_dkv, self.block_kv_dkv, self.block_kv_dkv_compute];
        backward.iter().all(Option::is_some)
            && (self.use_fused_bwd_kernel
                || [self.block_q_dq, self.block_kv_dq]
                    .iter()
                    .all(Option::is_some))
    }
}

impl Default for BlockSizes {
    fn default() -> Self {
        Self::get_default()
    }
}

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
