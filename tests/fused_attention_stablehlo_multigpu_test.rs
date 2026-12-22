//! Port of `jax/tests/fused_attention_stablehlo_multigpu_test.py`.

use jax::_src::cudnn::fused_attention_stablehlo::{
    canonical_bnth_shape, has_padding, normalize_layout, AttentionLayout, MaskType,
};

#[test]
fn fused_attention_mask_variants_are_distinct() {
    assert_ne!(MaskType::Padding, MaskType::PaddingCausal);
    assert_ne!(MaskType::NoMask, MaskType::Causal);
}

#[test]
fn fused_attention_layout_and_mask_contracts_are_frontend_only() {
    assert!(has_padding(MaskType::Padding));
    assert!(has_padding(MaskType::PaddingCausal));
    assert!(!has_padding(MaskType::Causal));
    assert_eq!(normalize_layout("bSnh").unwrap(), AttentionLayout::Btnh);
    assert_eq!(normalize_layout("BNTH").unwrap(), AttentionLayout::Bnth);
    assert_eq!(
        canonical_bnth_shape([2, 3, 4, 5], AttentionLayout::Btnh),
        [2, 4, 3, 5]
    );
    assert!(normalize_layout("bad").is_err());
}
