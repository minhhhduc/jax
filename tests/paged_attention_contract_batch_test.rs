use jax::_src::dtypes::DType;
use jax::experimental::pallas::ops::tpu::paged_attention::{
    paged_attention_kernel::{
        build_paged_attention_contract, MegacoreMode, MultiPageAsyncCopyDescriptor,
    },
    quantization_utils::{
        get_quantization_scales, quantize_to_int8, unquantize_from_int8,
        validate_quantized_tensor_contract, QuantizedTensor,
    },
    util::{grouped_query_attention_reference, validate_grouped_query_attention_contract},
};

#[test]
fn paged_attention_kernel_contract_matches_source() {
    assert_eq!(MegacoreMode::parse(None).unwrap(), MegacoreMode::None);
    assert_eq!(
        MegacoreMode::parse(Some("kv_head")).unwrap(),
        MegacoreMode::KvHead
    );
    assert!(MegacoreMode::parse(Some("bad")).is_err());

    let contract = build_paged_attention_contract(
        (4, 8, 64),
        (2, 10, 16, 64),
        (2, 10, 16, 64),
        &[4],
        DType::Int32,
        (4, 8),
        4,
        MegacoreMode::KvHead,
    )
    .unwrap();
    assert_eq!((contract.num_cores, contract.num_groups), (2, 4));
    assert_eq!(contract.pages_per_compute_block, 4);

    let copy = MultiPageAsyncCopyDescriptor::new(16, 4, 3, Some(1)).unwrap();
    assert_eq!(copy.page_indices_start_offset, 4);
    assert!(MultiPageAsyncCopyDescriptor::new(2, 1, 2, None).is_err());
    assert!(build_paged_attention_contract(
        (4, 8, 64),
        (2, 10, 16, 64),
        (2, 10, 16, 64),
        &[4],
        DType::Int32,
        (4, 8),
        0,
        MegacoreMode::None,
    )
    .is_err());
}

#[test]
fn paged_attention_quantization_and_util_contracts() {
    let q = quantize_to_int8(&[0.0, 1.0, -1.0, 2.0], &[2, 2]).unwrap();
    let contract = validate_quantized_tensor_contract(q.weight.len(), q.scales.len(), &q.shape)
        .unwrap();
    assert_eq!((contract.rows, contract.last_dim), (2, 2));
    assert!(validate_quantized_tensor_contract(3, 1, &[2, 2]).is_err());

    let empty = QuantizedTensor {
        weight: vec![],
        scales: vec![],
        shape: vec![],
    };
    assert!(validate_quantized_tensor_contract(empty.weight.len(), empty.scales.len(), &empty.shape)
        .is_err());

    let attention = validate_grouped_query_attention_contract(
        (1, 2, 2),
        (1, 1, 3, 2),
        (1, 1, 3, 2),
        &[1],
        Some(2.0),
        false,
    )
    .unwrap();
    assert_eq!(attention.num_groups, 2);
    assert!(validate_grouped_query_attention_contract(
        (1, 3, 2),
        (1, 2, 3, 2),
        (1, 2, 3, 2),
        &[1],
        None,
        false,
    )
    .is_err());
}

#[test]
fn paged_reference_and_quantization_roundtrip_match_source_contracts() {
    let output = grouped_query_attention_reference(
        &[1.2],
        &[0.1, 0.2, 0.3, 0.4],
        &[4.0, 3.0, 2.0, 1.0],
        &[2],
        1,
        1,
        1,
        4,
        1,
        None,
    )
    .unwrap();
    assert!((output[0] - 3.47).abs() < 0.01);

    let values = [0.0, 1.0, -1.0, 2.0];
    assert_eq!(get_quantization_scales(&values, 2).unwrap(), vec![1.0, 2.0]);
    let quantized = quantize_to_int8(&values, &[2, 2]).unwrap();
    let restored = unquantize_from_int8(&quantized).unwrap();
    assert_eq!(restored.len(), values.len());
    assert!((restored[1] - 1.0).abs() < 0.02);
    assert!((restored[3] - 2.0).abs() < 0.02);
}
