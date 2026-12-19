//! Port of `jax/tests/fused_attention_stablehlo_test.py`.

use jax::_src::cudnn::fused_attention_stablehlo::{FusedAttentionConfig, MaskType};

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
