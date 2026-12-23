use jax::_src::dtypes::DType;
use jax::experimental::pallas::ops::gpu::{
    all_gather_mgpu, attention_mgpu, blackwell_matmul_mgpu, blackwell_ragged_dot_mgpu,
    collective_matmul_mgpu, hopper_matmul_mgpu, hopper_mixed_type_matmul_mgpu,
    ragged_dot_mgpu, reduce_scatter_mgpu, transposed_ragged_dot_mgpu,
};

#[test]
fn gpu_directory_plans_public_frontend_contracts() {
    let gather = all_gather_mgpu::plan_all_gather_launch(
        &[1, 128],
        DType::Int32,
        1,
        1,
        all_gather_mgpu::AllGatherOptions {
            num_blocks: 1,
            tile_size: Some(128),
            vec_size: Some(1),
        },
    )
    .unwrap();
    assert_eq!(gather.plan.output_shape, vec![1, 128]);
    assert_eq!(gather.num_blocks, 1);

    let attention_config = attention_mgpu::TuningConfig {
        block_q: 64,
        block_kv: 64,
        max_concurrent_steps: 2,
        use_schedule_barrier: true,
        causal: true,
        compute_wgs_bwd: 1,
        block_q_dkv: None,
        block_kv_dkv: None,
        block_q_dq: None,
        block_kv_dq: None,
    };
    assert!(attention_mgpu::validate_attention_call(
        &[1, 128, 8, 64],
        &[1, 128, 2, 64],
        &[1, 128, 2, 64],
        DType::Float16,
        DType::Float16,
        DType::Float16,
        &attention_config,
        attention_mgpu::AttentionCallOptions {
            causal: true,
            save_residuals: false,
            cuda_runtime_version: Some(12080),
        },
    )
    .is_err());
    let attention = attention_mgpu::validate_attention_call(
        &[1, 128, 8, 64],
        &[1, 128, 2, 64],
        &[1, 128, 2, 64],
        DType::Float16,
        DType::Float16,
        DType::Float16,
        &attention_config,
        attention_mgpu::AttentionCallOptions {
            causal: true,
            save_residuals: true,
            cuda_runtime_version: Some(12091),
        },
    )
    .unwrap();
    assert_eq!(attention.q_heads_per_kv_head, 4);

    let blackwell = blackwell_matmul_mgpu::validate_matmul_config(
        (128, 64),
        (64, 128),
        DType::Float16,
        DType::Float16,
        &blackwell_matmul_mgpu::TuningConfig::default(),
    )
    .unwrap();
    assert_eq!((blackwell.m_iters, blackwell.n_iters, blackwell.k_iters), (1, 1, 1));

    let ragged_config = blackwell_ragged_dot_mgpu::TuningConfig {
        tile_m: 64,
        tile_n: 128,
        tile_k: 64,
        max_concurrent_steps: 2,
        collective: false,
        grid_tile_width: 1,
        grid_minor_dim: blackwell_matmul_mgpu::MatmulDimension::N,
        epilogue_tile_n: 64,
    };
    assert_eq!(
        blackwell_ragged_dot_mgpu::validate_ragged_dot_kernel(
            (128, 256),
            (2, 256, 128),
            2,
            DType::Float16,
            DType::Float16,
            &ragged_config,
        )
        .unwrap()
        .n_iters,
        1
    );
}

#[test]
fn gpu_directory_covers_matmul_and_collective_contracts() {
    let hopper = hopper_matmul_mgpu::validate_kernel_config(
        (128, 64),
        (64, 256),
        DType::Float16,
        DType::Float16,
        None,
        DType::Float16,
        &hopper_matmul_mgpu::TuningConfig::default(),
    )
    .unwrap();
    assert_eq!((hopper.cta_tile_m, hopper.cta_tile_n), (128, 256));
    assert_eq!(hopper_matmul_mgpu::resolve_num_sms(Some(132), 1).unwrap(), 132);

    let mixed = hopper_mixed_type_matmul_mgpu::validate_mixed_matmul_output(
        (128, 64),
        (64, 128),
        DType::Int8,
        DType::Float16,
        DType::Float32,
        &hopper_mixed_type_matmul_mgpu::TuningConfig::default(),
    )
    .unwrap();
    assert_eq!((mixed.0, mixed.1, mixed.2), (128, 256, DType::Float32));

    assert_eq!(collective_matmul_mgpu::min_kernel_time(&[("a", 4.0), ("b", 2.5)]).unwrap(), 2.5);
    assert!(collective_matmul_mgpu::min_kernel_time(&[]).is_err());
    assert_eq!(
        collective_matmul_mgpu::validate_all_gather_lhs_matmul(
            (128, 64),
            (64, 128),
            DType::Float16,
            DType::Float16,
            DType::Float16,
            1,
            1,
            1,
            1,
            &hopper_matmul_mgpu::TuningConfig::default(),
        )
        .unwrap(),
        128
    );
}

#[test]
fn gpu_directory_covers_ragged_reduce_and_transpose_contracts() {
    assert_eq!(ragged_dot_mgpu::validate_group_lengths(&[16, 32]).unwrap(), 48);
    assert!(ragged_dot_mgpu::validate_group_lengths(&[-1]).is_err());
    let group = ragged_dot_mgpu::GroupInfo::create(&[32, 32], 16, 0).unwrap();
    assert_eq!(group.actual_size, 16);
    assert_eq!(
        ragged_dot_mgpu::validate_ragged_dot(
            (128, 64),
            (2, 64, 128),
            2,
            DType::Float16,
            DType::Float16,
            64,
            false,
        )
        .unwrap(),
        (128, 64, 128, 2)
    );

    assert_eq!(reduce_scatter_mgpu::parse_reduction("xor").unwrap(), reduce_scatter_mgpu::Reduction::Xor);
    let reduce = reduce_scatter_mgpu::plan_reduce_scatter_with_reduction(
        &[1, 128],
        DType::Int32,
        1,
        Some(1),
        "add",
        Some(128),
        Some(1),
    )
    .unwrap();
    assert_eq!(reduce.output_shape, vec![1, 128]);
    assert!(reduce_scatter_mgpu::parse_reduction("median").is_err());

    transposed_ragged_dot_mgpu::validate_transposed_ragged_dot(
        (64, 128),
        (64, 128),
        DType::Float16,
        DType::Float16,
        64,
        64,
        64,
    )
    .unwrap();
    let bounds = transposed_ragged_dot_mgpu::compute_group_block_bounds(&[32, 32], 64).unwrap();
    assert_eq!(bounds.group_num_blocks, vec![1, 1]);
    assert!(transposed_ragged_dot_mgpu::compute_group_block_bounds(&[-1], 64).is_err());
}
