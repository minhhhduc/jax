//! Port of `jax/tests/cudnn_fusion_test.py`.

use jax::_src::cudnn::fusion::FusionOptions;

#[test]
fn fusion_options_default_and_new() {
    assert!(!FusionOptions::default().allow_reorder);
    assert!(FusionOptions::new(true).allow_reorder);
}

#[test]
fn cudnn_fusion_and_scaled_matmul_helpers() {
    use jax::_src::cudnn::fusion::{CUDNN_FUSION_CALL_TARGET, CUDNN_FUSION_PRIMITIVE_NAME};
    use jax::_src::cudnn::scaled_matmul_stablehlo::{
        BLOCK_SCALED_DOT_NAME, BlockScaleConfig, default_layouts,
        element_type_to_backend_config_type,
    };

    assert_eq!(CUDNN_FUSION_PRIMITIVE_NAME, "cudnn_fusion");
    assert_eq!(CUDNN_FUSION_CALL_TARGET, "__cudnn$fusion");
    assert_eq!(BLOCK_SCALED_DOT_NAME, "__op$block_scaled_dot");

    let cfg = BlockScaleConfig {
        mode: "mxfp8".to_owned(),
        block_size: 32,
        data_type: "f8_e4m3fn".to_owned(),
        scale_type: "ue8m0".to_owned(),
        global_scale: None,
        infer_only: false,
    };
    assert_eq!(cfg.block_size, 32);

    assert_eq!(
        default_layouts(&[&[2, 3, 4], &[5]]),
        vec![vec![2, 1, 0], vec![0]]
    );
    assert_eq!(element_type_to_backend_config_type("bf16").unwrap(), "BF16");
    assert_eq!(element_type_to_backend_config_type("f16").unwrap(), "F16");
    assert_eq!(element_type_to_backend_config_type("f32").unwrap(), "F32");
    assert!(element_type_to_backend_config_type("i32").is_err());

    use jax::_src::cudnn::fused_attention_stablehlo::{
        AttentionLayout, MaskType, bnth_output_layout_and_perm, canonical_bnth_shape, has_padding,
        normalize_layout,
    };
    assert!(has_padding(MaskType::Padding));
    assert!(has_padding(MaskType::PaddingCausal));
    assert!(!has_padding(MaskType::Causal));
    assert!(!has_padding(MaskType::Alibi));
    assert_eq!(normalize_layout("bsnh").unwrap(), AttentionLayout::Btnh);
    assert_eq!(normalize_layout("BNSH").unwrap(), AttentionLayout::Bnth);
    assert!(
        normalize_layout("invalid")
            .unwrap_err()
            .to_string()
            .contains("Unsupported qkv_layout: invalid")
    );
    assert_eq!(
        canonical_bnth_shape([2, 8, 4, 16], AttentionLayout::Btnh),
        [2, 4, 8, 16]
    );
    assert_eq!(
        canonical_bnth_shape([2, 4, 8, 16], AttentionLayout::Bnth),
        [2, 4, 8, 16]
    );
    assert_eq!(
        bnth_output_layout_and_perm(AttentionLayout::Bnth),
        ([3, 2, 1, 0], [0, 1, 2, 3])
    );
    assert_eq!(
        bnth_output_layout_and_perm(AttentionLayout::Btnh),
        ([3, 1, 2, 0], [0, 2, 1, 3])
    );
}
