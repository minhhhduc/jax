//! Port of `jax/tests/fused_attention_stablehlo_test.py`.

use jax::_src::cudnn::fused_attention_stablehlo::{
    FusedAttentionConfig, MaskType,
};

#[test]
fn fused_attention_config_fields_and_mask_types() {
    let cfg = FusedAttentionConfig {
        scale: 0.125,
        mask_type: MaskType::Causal,
        is_causal_from_bottom_right: false,
    };
    assert_eq!(cfg.mask_type, MaskType::Causal);
    assert_ne!(MaskType::Causal, MaskType::NoMask);
    assert!(!cfg.is_causal_from_bottom_right);
}

#[test]
fn fused_attention_frontend_defaults_and_validation() {
    let cfg = FusedAttentionConfig::with_head_dim(16, MaskType::PaddingCausal);
    assert!((cfg.scale - 0.25).abs() < 1e-12);
    assert!(cfg.is_causal());
    assert!(cfg.validate().is_ok());
    assert!(FusedAttentionConfig {
        scale: 0.0,
        mask_type: MaskType::NoMask,
        is_causal_from_bottom_right: false,
    }
    .validate()
    .is_err());
}
