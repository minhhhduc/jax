use jax::_src::dtypes::DType;
use jax::experimental::pallas::ops::gpu::{
    all_gather_mgpu, attention_mgpu, blackwell_matmul_mgpu, blackwell_ragged_dot_mgpu,
    collective_matmul_mgpu, hopper_matmul_mgpu, hopper_mixed_type_matmul_mgpu, ragged_dot_mgpu,
    reduce_scatter_mgpu, transposed_ragged_dot_mgpu,
};

#[test]
fn gpu_ops_expose_one_contract_per_source_module() {
    assert_eq!(all_gather_mgpu::KERNEL_NAME, "all_gather_mgpu");
    assert_eq!(attention_mgpu::KERNEL_NAME, "attention_mgpu");
    assert_eq!(blackwell_matmul_mgpu::KERNEL_NAME, "blackwell_matmul_mgpu");
    assert_eq!(blackwell_ragged_dot_mgpu::KERNEL_NAME, "blackwell_ragged_dot_mgpu");
    assert_eq!(collective_matmul_mgpu::KERNEL_NAME, "collective_matmul_mgpu");
    assert_eq!(hopper_matmul_mgpu::KERNEL_NAME, "hopper_matmul_mgpu");
    assert_eq!(hopper_mixed_type_matmul_mgpu::KERNEL_NAME, "hopper_mixed_type_matmul_mgpu");
    assert_eq!(ragged_dot_mgpu::KERNEL_NAME, "ragged_dot_mgpu");
    assert_eq!(reduce_scatter_mgpu::KERNEL_NAME, "reduce_scatter_mgpu");
    assert_eq!(transposed_ragged_dot_mgpu::KERNEL_NAME, "transposed_ragged_dot_mgpu");
}

#[test]
fn blackwell_ragged_dot_validates_the_native_boundary_contract() {
    let config = blackwell_ragged_dot_mgpu::TuningConfig {
        tile_m: 64,
        tile_n: 128,
        tile_k: 64,
        max_concurrent_steps: 2,
        collective: false,
        grid_tile_width: 1,
        grid_minor_dim: blackwell_matmul_mgpu::MatmulDimension::N,
        epilogue_tile_n: 64,
    };
    let plan = blackwell_ragged_dot_mgpu::validate_ragged_dot_kernel(
        (128, 256),
        (2, 256, 128),
        2,
        DType::Float16,
        DType::Float16,
        &config,
    )
    .unwrap();
    assert_eq!((plan.m_iters, plan.n_iters, plan.k_iters), (2, 1, 4));
    assert!(blackwell_ragged_dot_mgpu::validate_ragged_dot_kernel(
        (128, 256),
        (2, 128, 128),
        2,
        DType::Float16,
        DType::Float16,
        &config,
    )
    .is_err());
}

#[test]
fn existing_gpu_planners_keep_frontend_only_behavior() {
    let plan = all_gather_mgpu::plan_all_gather(
        &[1, 128],
        DType::Int32,
        1,
        1,
        Some(128),
        Some(1),
    )
    .unwrap();
    assert_eq!(plan.output_shape, vec![1, 128]);
    assert!(reduce_scatter_mgpu::plan_reduce_scatter(
        &[1, 127],
        DType::Int32,
        1,
        Some(1),
        Some(128),
        Some(1),
    )
    .is_err());
}

#[test]
fn mgpu_collective_planners_match_source_defaults_and_errors() {
    let gather = all_gather_mgpu::plan_all_gather(&[1, 128], DType::Int32, 1, 0, None, None)
        .unwrap();
    assert_eq!(gather.output_shape, vec![1, 128]);
    assert_eq!((gather.vec_size, gather.tile_size), (1, 128));
    assert!(all_gather_mgpu::plan_all_gather(&[1, 128], DType::Int32, 1, 0, None, Some(2))
        .is_err());

    let reduce = reduce_scatter_mgpu::plan_reduce_scatter(
        &[128],
        DType::Int32,
        1,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(reduce.output_shape, vec![128]);
    assert_eq!(reduce.vec_size, 1);
    for (name, expected) in [
        ("add", reduce_scatter_mgpu::Reduction::Add),
        ("min", reduce_scatter_mgpu::Reduction::Min),
        ("max", reduce_scatter_mgpu::Reduction::Max),
        ("and", reduce_scatter_mgpu::Reduction::And),
        ("or", reduce_scatter_mgpu::Reduction::Or),
        ("xor", reduce_scatter_mgpu::Reduction::Xor),
    ] {
        assert_eq!(reduce_scatter_mgpu::parse_reduction(name).unwrap(), expected);
    }
    assert!(reduce_scatter_mgpu::parse_reduction("mul").is_err());
    assert!(collective_matmul_mgpu::min_kernel_time(&[("a", 3.0), ("b", 2.0)]).is_ok());
    assert!(collective_matmul_mgpu::min_kernel_time(&[]).is_err());
}

#[test]
fn mgpu_ragged_planners_match_source_group_contracts() {
    let info = ragged_dot_mgpu::GroupInfo::create(&[3, 5], 4, 0).unwrap();
    assert_eq!((info.group_id, info.block_start, info.actual_size), (0, 0, 3));
    let ragged = ragged_dot_mgpu::validate_ragged_dot(
        (128, 64),
        (2, 64, 128),
        2,
        DType::Float16,
        DType::Float16,
        64,
        false,
    )
    .unwrap();
    assert_eq!(ragged, (128, 64, 128, 2));
    assert!(ragged_dot_mgpu::validate_ragged_dot(
        (128, 64),
        (2, 64, 128),
        1,
        DType::Float16,
        DType::Float16,
        64,
        false,
    )
    .is_err());

    let bounds = transposed_ragged_dot_mgpu::compute_group_block_bounds(&[3, 5], 4).unwrap();
    assert_eq!(bounds.group_starts, vec![0, 3]);
    assert_eq!(bounds.group_block_ends, vec![4, 8]);
    assert_eq!(bounds.group_num_blocks, vec![1, 2]);
    assert!(transposed_ragged_dot_mgpu::validate_transposed_ragged_dot(
        (64, 128),
        (64, 128),
        DType::Float16,
        DType::Float16,
        128,
        128,
        64,
    )
    .is_ok());
}

#[test]
fn mgpu_matmul_and_attention_contracts_match_source() {
    let blackwell = blackwell_matmul_mgpu::TuningConfig::default();
    let plan = blackwell_matmul_mgpu::validate_matmul_config(
        (128, 64),
        (64, 128),
        DType::Float16,
        DType::Float16,
        &blackwell,
    )
    .unwrap();
    assert_eq!((plan.m_iters, plan.n_iters, plan.k_iters), (1, 1, 1));
    assert!(blackwell_matmul_mgpu::validate_matmul_config(
        (127, 64),
        (64, 128),
        DType::Float16,
        DType::Float16,
        &blackwell,
    )
    .is_err());

    let ragged_config = blackwell_ragged_dot_mgpu::TuningConfig {
        tile_m: 128,
        tile_n: 128,
        tile_k: 64,
        max_concurrent_steps: 2,
        collective: false,
        grid_tile_width: 1,
        grid_minor_dim: blackwell_matmul_mgpu::MatmulDimension::N,
        epilogue_tile_n: 64,
    };
    assert!(blackwell_ragged_dot_mgpu::validate_ragged_dot_kernel(
        (128, 64),
        (2, 64, 128),
        2,
        DType::Float16,
        DType::Float16,
        &ragged_config,
    )
    .is_ok());

    let hopper = hopper_matmul_mgpu::TuningConfig {
        wg_dimension: hopper_matmul_mgpu::MatmulDimension::M,
        ..hopper_matmul_mgpu::TuningConfig::default()
    };
    let hopper_plan = hopper_matmul_mgpu::validate_kernel_config(
        (256, 64),
        (64, 128),
        DType::Float16,
        DType::Float16,
        None,
        DType::Float16,
        &hopper,
    )
    .unwrap();
    assert_eq!(hopper_plan.k_iters, 1);
    assert_eq!(hopper_matmul_mgpu::resolve_num_sms(None, 132).unwrap(), 132);

    assert!(hopper_mixed_type_matmul_mgpu::validate_mixed_matmul(
        (128, 64),
        (64, 128),
        DType::Int8,
        DType::Float16,
        &hopper,
    )
    .is_ok());
    assert!(hopper_mixed_type_matmul_mgpu::validate_mixed_matmul(
        (128, 64),
        (64, 128),
        DType::Float16,
        DType::Float16,
        &hopper,
    )
    .is_err());

    let attention = attention_mgpu::TuningConfig {
        block_q: 64,
        block_kv: 64,
        max_concurrent_steps: 2,
        use_schedule_barrier: true,
        causal: false,
        compute_wgs_bwd: 1,
        block_q_dkv: None,
        block_kv_dkv: None,
        block_q_dq: None,
        block_kv_dq: None,
    };
    let attention_plan = attention_mgpu::validate_attention_call(
        &[2, 128, 8, 64],
        &[2, 64, 2, 64],
        &[2, 64, 2, 64],
        DType::Float16,
        DType::Float16,
        DType::Float16,
        &attention,
        attention_mgpu::AttentionCallOptions {
            causal: false,
            save_residuals: false,
            cuda_runtime_version: None,
        },
    )
    .unwrap();
    assert_eq!(attention_plan.q_heads_per_kv_head, 4);
    assert!(attention_mgpu::validate_causal_cuda_runtime(true, 12080).is_err());
}

#[test]
fn mgpu_collective_matmul_validation_keeps_native_boundary_thin() {
    let config = hopper_matmul_mgpu::TuningConfig::default();
    let output_tile = collective_matmul_mgpu::validate_all_gather_lhs_matmul(
        (128, 64),
        (64, 128),
        DType::Float16,
        DType::Float16,
        DType::Float16,
        1,
        1,
        1,
        1,
        &config,
    )
    .unwrap();
    assert_eq!(output_tile, 128);
    assert!(collective_matmul_mgpu::validate_all_gather_lhs_matmul(
        (128, 64),
        (64, 128),
        DType::Float16,
        DType::Float16,
        DType::Int32,
        1,
        1,
        1,
        1,
        &config,
    )
    .is_err());
}
