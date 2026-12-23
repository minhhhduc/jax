use jax::_src::dtypes::DType;
use jax::experimental::pallas::ops::tpu::ragged_paged_attention::{
    kernel::{
        build_ragged_attention_contract, dynamic_validate_inputs, get_dtype_packing,
        get_min_heads_per_blk, MultiPageAsyncCopyDescriptor,
    },
    tuned_block_sizes::{
        get_device_name, get_min_page_size_default, get_tpu_version, next_power_of_2,
    },
};

#[test]
fn ragged_kernel_frontend_contracts_match_source() {
    assert_eq!(get_dtype_packing(DType::Float32).unwrap(), 1);
    assert_eq!(get_dtype_packing(DType::Bfloat16).unwrap(), 2);
    assert_eq!(
        get_min_heads_per_blk(8, 4, DType::Float32, DType::Bfloat16).unwrap(),
        (8, 4)
    );

    let contract = build_ragged_attention_contract(
        (64, 8, 64),
        (16, 16, 4, 64),
        &[4],
        DType::Int32,
        (4, 8),
        DType::Int32,
        &[5],
        DType::Int32,
        &[1],
        DType::Bfloat16,
        DType::Bfloat16,
        Some(32),
        None,
        Some(4),
        Some(8),
        Some(1024),
    )
    .unwrap();
    assert_eq!(
        (
            contract.num_q_heads_per_blk,
            contract.num_combined_kv_heads_per_blk
        ),
        (8, 4)
    );

    let copy = MultiPageAsyncCopyDescriptor::new(1, 4, 2, 5, 4).unwrap();
    assert_eq!(copy.end_page_idx, 5);
    assert!(MultiPageAsyncCopyDescriptor::new(4, 4, 0, 1, 1).is_err());
    assert!(get_min_heads_per_blk(3, 4, DType::Float32, DType::Bfloat16).is_err());
}

#[test]
fn ragged_tuning_device_contracts_match_source() {
    assert_eq!(get_tpu_version("CPU").unwrap(), -1);
    assert_eq!(get_tpu_version("TPU7x").unwrap(), 7);
    assert_eq!(get_tpu_version("TPU v5p").unwrap(), 5);
    assert_eq!(get_device_name("TPU v5p", None), "TPU v5");
    assert_eq!(get_device_name("CPU", Some(4)), "CPU-4");
    assert_eq!(next_power_of_2(17).unwrap(), 32);
    assert!(next_power_of_2(0).is_err());
    assert_eq!(get_min_page_size_default(1024).unwrap(), 64);
}

#[test]
fn ragged_runtime_and_option_validation_match_source() {
    assert!(dynamic_validate_inputs(16, 4, 2, 2, &[5, 8], &[0, 5, 13], 2).is_ok());
    assert!(dynamic_validate_inputs(16, 4, 2, 2, &[3, 3], &[0, 4, 7], 2).is_err());
    assert!(dynamic_validate_inputs(8, 4, 2, 1, &[8, 8], &[0, 4, 8], 2).is_err());

    let build = |sliding_window, soft_cap| {
        build_ragged_attention_contract(
            (64, 8, 64),
            (16, 16, 4, 64),
            &[4],
            DType::Int32,
            (4, 8),
            DType::Int32,
            &[5],
            DType::Int32,
            &[1],
            DType::Bfloat16,
            DType::Bfloat16,
            sliding_window,
            soft_cap,
            Some(4),
            Some(8),
            Some(1024),
        )
    };
    assert!(build(Some(0), None).is_err());
    assert!(build(None, Some(0.0)).is_err());
}
