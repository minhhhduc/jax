use jax::experimental::pallas::ops::tpu::splash_attention::{
    splash_attention_kernel::{
        from_head_minor, get_kernel_name, BlockSizes, QKVLayout, SegmentIds,
    },
    splash_attention_mask::{make_causal_mask, make_chunk_attention_mask, ComputableMask},
    splash_attention_mask_info::{check_mask, downcast_to_small_type, SmallIntArray},
};

#[test]
fn splash_kernel_descriptors_match_source_defaults_and_validation() {
    let defaults = BlockSizes::get_default();
    assert_eq!((defaults.block_q, defaults.block_kv), (128, 128));
    assert!(defaults.has_backward_blocks());
    assert_eq!(defaults.normalized().unwrap(), defaults);
    assert_eq!(
        from_head_minor(&[1, 2, 3], QKVLayout::HeadDimMinor).unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        from_head_minor(&[1, 2, 3], QKVLayout::SeqMinor).unwrap(),
        vec![1, 3, 2]
    );
    assert!(from_head_minor(&[1], QKVLayout::SeqMinor).is_err());
    assert_eq!(
        get_kernel_name(true, true, true, "fwd").unwrap(),
        "splash_mqa_fwd_segmented_residuals"
    );

    let ids = SegmentIds::new([0, 0, 1], [0, 1, 1]);
    assert_eq!(ids.q.len(), 3);
    assert_eq!(ids.kv.len(), 3);

    let mut fused = defaults;
    fused.use_fused_bwd_kernel = true;
    fused.block_q_dq = Some(128);
    assert!(fused.normalized().is_err());
}

#[test]
fn splash_masks_and_mask_info_keep_frontend_safety_checks() {
    let causal = make_causal_mask((2, 3), 0).unwrap();
    assert_eq!(causal, vec![true, false, false, true, true, false]);
    assert!(make_chunk_attention_mask((2, 2), 0).is_err());

    let computed = ComputableMask::causal((4, 4), 0, 1).unwrap();
    assert_eq!(computed.slice(1..3, 0..3).unwrap().len(), 6);
    assert!(computed.slice(0..5, 0..1).is_err());
    assert!(check_mask(&[true, false, true, true], (2, 2)).is_ok());
    assert!(check_mask(&[true, false, false, false], (2, 2)).is_err());

    assert!(matches!(
        downcast_to_small_type(&[1, 2, 3]).unwrap(),
        SmallIntArray::I8(_)
    ));
    assert!(downcast_to_small_type(&[-1]).is_err());
}
