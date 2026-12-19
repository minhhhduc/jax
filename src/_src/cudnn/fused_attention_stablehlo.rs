//! Port of `jax/_src/cudnn/fused_attention_stablehlo.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Upstream `AttentionLayout` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionLayout {
    Btnh = 0,
    Bnth = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskType {
    NoMask = 0,
    Padding = 1,
    Causal = 2,
    PaddingCausal = 3,
    Alibi = 4,
}

/// Upstream `has_padding(mask_type)`.
pub fn has_padding(mask_type: MaskType) -> bool {
    matches!(mask_type, MaskType::Padding | MaskType::PaddingCausal)
}

/// Upstream `_normalize_layout(layout)`.
pub fn normalize_layout(layout: &str) -> Result<AttentionLayout, CoreIrError> {
    let upper = layout.to_ascii_uppercase();
    match upper.as_str() {
        "BSNH" | "BTNH" => Ok(AttentionLayout::Btnh),
        "BNSH" | "BNTH" => Ok(AttentionLayout::Bnth),
        _ => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Unsupported qkv_layout: {layout}"),
        ))),
    }
}

/// Upstream `_canonical_bnth_shape(shape, layout)`.
pub fn canonical_bnth_shape(shape: [usize; 4], layout: AttentionLayout) -> [usize; 4] {
    match layout {
        AttentionLayout::Bnth => shape,
        AttentionLayout::Btnh => [shape[0], shape[2], shape[1], shape[3]],
    }
}

/// Upstream `_bnth_output_layout_and_perm(layout)`.
pub fn bnth_output_layout_and_perm(layout: AttentionLayout) -> ([usize; 4], [usize; 4]) {
    match layout {
        AttentionLayout::Bnth => ([3, 2, 1, 0], [0, 1, 2, 3]),
        AttentionLayout::Btnh => ([3, 1, 2, 0], [0, 2, 1, 3]),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedAttentionConfig {
    pub scale: f64,
    pub mask_type: MaskType,
    pub is_causal_from_bottom_right: bool,
}

impl FusedAttentionConfig {
    pub fn with_head_dim(head_dim: usize, mask_type: MaskType) -> Self {
        let scale = if head_dim > 0 {
            1.0 / (head_dim as f64).sqrt()
        } else {
            1.0
        };
        Self {
            scale,
            mask_type,
            is_causal_from_bottom_right: false,
        }
    }

    pub fn is_causal(&self) -> bool {
        matches!(self.mask_type, MaskType::Causal | MaskType::PaddingCausal)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err("attention scale must be finite and positive");
        }
        Ok(())
    }
}
