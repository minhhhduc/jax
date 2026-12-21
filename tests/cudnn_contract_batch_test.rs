use std::collections::BTreeMap;

use jax::_src::cudnn::fused_attention_stablehlo::{
    AttentionCallOptions, AttentionLayout, FP8_PARAMS_KEYS, MaskType, TensorSpec,
    backward_output_count, check_is_flash_attention, check_layout,
    create_dot_product_attention_backend_config, forward_output_shapes, get_custom_call_name,
    get_large_negative_number, params_from_keys, validate_dot_product_attention,
};
use jax::_src::cudnn::fusion::{
    CUDNN_FUSION_CALL_TARGET, FusionDescriptor, validate_fusion_descriptor,
};
use jax::_src::cudnn::scaled_matmul_stablehlo::{
    BlockScaleConfig, DotDimensionNumbers, MatmulSharding, ScaledMatmulConfig,
    build_scaled_matmul_descriptor, default_mxfp8_config, get_output_sharding, quantize_plan,
    scaled_dot_general_descriptor,
};

#[test]
fn cudnn_attention_contract_builds_descriptors_and_validates_errors() {
    let q = TensorSpec::new(vec![2, 8, 4, 16], "float16");
    let k = TensorSpec::new(vec![2, 8, 4, 16], "float16");
    let v = TensorSpec::new(vec![2, 8, 4, 16], "float16");
    check_layout(
        &q,
        &k,
        &v,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        AttentionLayout::Btnh,
    )
    .unwrap();

    let mut options = AttentionCallOptions::default();
    options.cudnn_version = Some(91300);
    options.mask_type = MaskType::Causal;
    let descriptor = validate_dot_product_attention(
        &q,
        &k,
        &v,
        None,
        None,
        None,
        None,
        None,
        None,
        &options,
        None,
        Some((9, 0)),
    )
    .unwrap();
    assert_eq!(descriptor.layout, AttentionLayout::Btnh);
    assert_eq!(
        forward_output_shapes(&q.shape, &v.shape, descriptor.layout, None, true).unwrap(),
        vec![vec![2, 8, 4, 16], vec![2, 4, 8]]
    );
    assert_eq!(backward_output_count(false), 3);

    let json = create_dot_product_attention_backend_config(
        2,
        8,
        4,
        4,
        "float16",
        0.125,
        42,
        0.0,
        MaskType::Causal,
        AttentionLayout::Btnh,
        None,
        1,
        false,
        false,
    )
    .unwrap();
    assert!(json.contains("cudnn_fmha_backend_config"));
    assert_eq!(
        get_custom_call_name(false, false, false, false).unwrap(),
        "__cudnn$fmhaSoftmax"
    );
    assert_eq!(get_large_negative_number("float16").unwrap(), -32768.0);
    assert!(
        check_is_flash_attention(
            &q,
            &v,
            AttentionLayout::Btnh,
            91300,
            false,
            false,
            false,
            false,
            false,
            false,
            Some((9, 0)),
        )
        .is_ok()
    );
}

#[test]
fn cudnn_fp8_and_fusion_contracts_preserve_source_order() {
    let mut params = BTreeMap::new();
    for (index, key) in FP8_PARAMS_KEYS.iter().enumerate() {
        params.insert((*key).to_owned(), index as f64);
    }
    assert_eq!(
        params_from_keys(&params, &["descale_q", "scale_o"]).unwrap(),
        vec![4.0, 9.0]
    );

    let fusion = FusionDescriptor::new("gemm", 3, 1).unwrap();
    validate_fusion_descriptor(&fusion).unwrap();
    assert_eq!(fusion.call_target, CUDNN_FUSION_CALL_TARGET);
    assert!(FusionDescriptor::new("", 1, 1).is_err());
}

#[test]
fn scaled_matmul_contract_covers_shapes_quantization_and_sharding() {
    let config = ScaledMatmulConfig::with_dtype("float32");
    let descriptor =
        build_scaled_matmul_descriptor(&[2, 4, 32], &[2, 8, 32], &[2, 4, 1], &[2, 8, 1], &config)
            .unwrap();
    assert_eq!(descriptor.output_shape, [2, 4, 8]);

    let block = default_mxfp8_config();
    assert_eq!(quantize_plan(&[2, 4, 32], &block).unwrap().blocks, 1);
    assert!(
        BlockScaleConfig::new("invalid", 32, "f8_e4m3fn", "float8_e8m0fnu", None, false)
            .validate()
            .is_err()
    );

    let dims = DotDimensionNumbers::new([2], [2], [0], [0]);
    let dot = scaled_dot_general_descriptor(&[2, 4, 32], &[2, 8, 32], dims, None, None).unwrap();
    assert_eq!(dot.output_shape, vec![2, 4, 8]);

    let replicated = MatmulSharding::new([None, None, None]);
    let output = get_output_sharding(&[
        replicated.clone(),
        replicated.clone(),
        replicated.clone(),
        replicated,
    ])
    .unwrap();
    assert_eq!(output.spec, [None, None, None]);
}
