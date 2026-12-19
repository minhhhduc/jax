//! Tests for deepened `cudnn`, `colocated_python`, and `experimental::thunky`.

use jax::_src::cudnn::fused_attention_stablehlo::{FusedAttentionConfig, MaskType};
use jax::_src::cudnn::scaled_matmul_stablehlo::ScaledMatmulConfig;
use jax::experimental::colocated_python::ColocatedSpec;
use jax::experimental::thunky::Thunk;

#[test]
fn cudnn_attention_and_scaled_matmul_validation() {
    let attn = FusedAttentionConfig::with_head_dim(64, MaskType::Causal);
    assert!((attn.scale - 0.125).abs() < 1e-12);
    assert!(attn.is_causal());
    assert!(attn.validate().is_ok());

    let bad = FusedAttentionConfig {
        scale: 0.0,
        mask_type: MaskType::NoMask,
        is_causal_from_bottom_right: false,
    };
    assert!(bad.validate().is_err());

    assert!(ScaledMatmulConfig::with_dtype("f8_e4m3fn").is_fp8());
    assert!(!ScaledMatmulConfig::with_dtype("bf16").is_fp8());
}

#[test]
fn colocated_spec_and_thunk_lifecycle() {
    assert!(ColocatedSpec::new("worker", 2).validate().is_ok());
    assert!(ColocatedSpec::new("", 2).validate().is_err());
    assert!(ColocatedSpec::new("worker", 0).validate().is_err());

    let mut t = Thunk::empty();
    assert!(!t.is_initialized());
    assert_eq!(*t.get_or_init(|| 99), 99);
    assert!(t.is_initialized());
    assert_eq!(t.take(), Some(99));
    assert!(!t.is_initialized());
}
