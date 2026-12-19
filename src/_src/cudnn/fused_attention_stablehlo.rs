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
