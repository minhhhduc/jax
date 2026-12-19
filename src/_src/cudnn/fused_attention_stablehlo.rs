//! Port of `jax/_src/cudnn/fused_attention_stablehlo.py`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskType {
    NoMask,
    Padding,
    Causal,
    PaddingCausal,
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
