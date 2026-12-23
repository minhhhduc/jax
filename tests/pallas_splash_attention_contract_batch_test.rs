use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::experimental::pallas::ops::tpu::splash_attention::{
    splash_attention_kernel::{
        from_head_minor, get_kernel_name, BlockSizes, QKVLayout, SegmentIds,
    },
    splash_attention_mask::{
        make_causal_mask, make_chunk_attention_mask, make_local_attention_mask, mask_and,
        mask_or, ComputableMask,
    },
    splash_attention_mask_info::{
        check_mask, classify_block_mask, downcast_to_small_type, validate_dynamic_mask_contract,
        SmallIntArray,
    },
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

#[test]
fn splash_lazy_windows_and_mask_composition_match_source() {
    assert_eq!(
        make_local_attention_mask((2, 4), (Some(1), Some(1)), 0).unwrap(),
        vec![true, true, false, false, true, true, true, false]
    );
    assert_eq!(
        make_chunk_attention_mask((4, 4), 2).unwrap(),
        vec![
            true, false, false, false, true, true, false, false, false, false, true, false,
            false, false, true, true,
        ]
    );
    assert_eq!(
        mask_or(&[true, false, false], &[false, true, false]).unwrap(),
        vec![true, true, false]
    );
    assert_eq!(
        mask_and(&[true, false, true], &[false, true, true]).unwrap(),
        vec![false, false, true]
    );
    assert!(mask_or(&[true], &[true, false]).is_err());

    let lazy = ComputableMask::local((4, 4), (Some(1), Some(1)), 0, 1).unwrap();
    assert_eq!(
        lazy.slice(0..2, 0..3).unwrap(),
        vec![true, true, false, true, true, true]
    );
    assert!(lazy.slice(0..5, 0..1).is_err());
    assert!(ComputableMask::causal((4, 4), 0, 0).is_err());
}

#[test]
fn splash_dynamic_mask_descriptors_and_kernel_errors_match_source() {
    let shape = validate_dynamic_mask_contract(&[2, 8, 16], (4, 4), 1, 2).unwrap();
    assert_eq!(
        (
            shape.head_count,
            shape.q_blocks_count,
            shape.kv_blocks_count,
            shape.heads_per_shard,
            shape.q_blocks_per_shard,
        ),
        (2, 2, 4, 2, 1)
    );
    let error = validate_dynamic_mask_contract(&[2, 7, 16], (4, 4), 1, 1).unwrap_err();
    assert!(matches!(
        error,
        CoreIrError::Source(ref source)
            if source.class() == SourceErrorClass::ValueError
                && source.message().contains("q_block_size=4")
    ));

    assert_eq!(classify_block_mask(&[]), 0);
    assert_eq!(classify_block_mask(&[false, false]), 0);
    assert_eq!(classify_block_mask(&[true, false]), 1);
    assert_eq!(classify_block_mask(&[true, true]), 2);
    assert!(matches!(downcast_to_small_type(&[128]), Ok(SmallIntArray::I16(_))));
    assert!(matches!(downcast_to_small_type(&[32_768]), Ok(SmallIntArray::I32(_))));

    assert!(get_kernel_name(false, false, false, "fwd").is_ok());
    let error = get_kernel_name(false, true, false, "dkv").unwrap_err();
    assert!(matches!(
        error,
        CoreIrError::Source(ref source)
            if source.class() == SourceErrorClass::AssertionError
                && source.message().contains("Saving residuals")
    ));
}
