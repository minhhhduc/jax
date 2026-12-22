use jax::_src::dtypes::DType;
use jax::experimental::pallas::ops::gpu::{
    all_gather_mgpu, attention_mgpu, blackwell_matmul_mgpu, blackwell_ragged_dot_mgpu,
    collective_matmul_mgpu, hopper_matmul_mgpu, hopper_mixed_type_matmul_mgpu,
    ragged_dot_mgpu, reduce_scatter_mgpu, transposed_ragged_dot_mgpu,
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
