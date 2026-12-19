//! Port of `jax/tests/fused_attention_stablehlo_multigpu_test.py`.

use jax::_src::cudnn::fused_attention_stablehlo::MaskType;

#[test]
fn fused_attention_mask_variants_are_distinct() {
    assert_ne!(MaskType::Padding, MaskType::PaddingCausal);
    assert_ne!(MaskType::NoMask, MaskType::Causal);
}
