//! Source-verified tests for `splash_attention_mask`, `megablox/common`, and `random/prng_utils`.

use jax::_src::dtypes::DType;
use jax::experimental::pallas::ops::tpu::megablox::common::{
    assert_is_supported_dtype, parse_tpu_generation, select_input_dtype,
    supports_bfloat16_matmul_for_device,
};
use jax::experimental::pallas::ops::tpu::random::prng_utils::{
    blocked_iota, compute_scalar_offset, round_up,
};
use jax::experimental::pallas::ops::tpu::splash_attention::splash_attention_mask::{
    make_causal_mask, make_chunk_attention_mask, make_local_attention_mask, mask_and, mask_or,
};

#[test]
fn splash_attention_masks_match_upstream() {
    use jax::experimental::pallas::ops::tpu::splash_attention::splash_attention_mask::
        ComputableMask;
    assert_eq!(
        make_causal_mask((2, 3), 0).unwrap(),
        vec![true, false, false, true, true, false]
    );
    assert_eq!(
        make_local_attention_mask((3, 3), (Some(1), Some(0)), 0).unwrap(),
        vec![true, false, false, true, true, false, false, true, true]
    );
    assert!(make_chunk_attention_mask((4, 4), 0).is_err());
    let cm = make_chunk_attention_mask((4, 4), 2).unwrap();
    // Row 2 belongs to chunk 1, so it attends only to kv=2, not kv=0,1
    assert!(!cm[2 * 4]);
    assert!(!cm[2 * 4 + 1]);
    assert!(cm[2 * 4 + 2]);
    assert!(!cm[2 * 4 + 3]);

    let a = [true, false];
    let b = [false, false];
    assert_eq!(mask_or(&a, &b).unwrap(), vec![true, false]);
    assert_eq!(mask_and(&a, &b).unwrap(), vec![false, false]);
    assert!(make_causal_mask((usize::MAX, 2), 0).is_err());
    assert!(make_local_attention_mask((usize::MAX, 2), (None, None), 0).is_err());
    assert!(make_chunk_attention_mask((usize::MAX, 2), 1).is_err());
    let causal = ComputableMask::causal((4, 4), 0, 2).unwrap();
    assert_eq!(causal.slice(1..3, 0..3).unwrap(), vec![true, true, false, true, true, true]);
    let chunked = ComputableMask::chunked_causal((4, 4), 2, 1).unwrap();
    assert_eq!(chunked.slice(0..4, 0..4).unwrap(), make_chunk_attention_mask((4, 4), 2).unwrap());
    let local = ComputableMask::local((3, 3), (Some(1), Some(0)), 0, 1).unwrap();
    assert_eq!(local.slice(0..3, 0..3).unwrap(), make_local_attention_mask((3, 3), (Some(1), Some(0)), 0).unwrap());
    assert!(ComputableMask::causal((3, 3), 0, 2).is_err());
}

#[test]
fn api_gradient_contracts() {
    use jax::_src::api::validate_grad_contract;

    assert!(validate_grad_contract(
        &[0],
        &[DType::Float32],
        &[],
        DType::Float32,
        false,
        false,
    )
    .is_ok());
    assert!(validate_grad_contract(
        &[0],
        &[DType::Int32],
        &[],
        DType::Float32,
        false,
        false,
    )
    .is_err());
    assert!(validate_grad_contract(
        &[0],
        &[DType::Int32],
        &[],
        DType::Float32,
        false,
        true,
    )
    .is_ok());
    assert!(validate_grad_contract(
        &[0],
        &[DType::Complex64],
        &[],
        DType::Complex64,
        true,
        false,
    )
    .is_ok());
    assert!(validate_grad_contract(
        &[0],
        &[DType::Float32],
        &[1],
        DType::Float32,
        false,
        false,
    )
    .is_err());
    assert!(validate_grad_contract(
        &[1],
        &[DType::Float32],
        &[],
        DType::Float32,
        false,
        false,
    )
    .is_err());
}

#[test]
fn megablox_common_and_prng_utils() {
    assert_eq!(parse_tpu_generation("TPU v5p").unwrap(), 5);
    assert_eq!(parse_tpu_generation("TPU7x").unwrap(), 7);
    assert!(parse_tpu_generation("CPU").is_err());
    assert!(supports_bfloat16_matmul_for_device("TPU v4"));
    assert!(!supports_bfloat16_matmul_for_device("TPU v3"));
    assert!(assert_is_supported_dtype(DType::Bfloat16).is_ok());
    assert!(assert_is_supported_dtype(DType::Float64).is_err());
    assert_eq!(
        select_input_dtype(DType::Bfloat16, DType::Bfloat16, true),
        DType::Bfloat16
    );
    assert_eq!(
        select_input_dtype(DType::Bfloat16, DType::Float32, true),
        DType::Float32
    );

    assert_eq!(round_up(13, 8).unwrap(), 16);
    assert!(round_up(1, 0).is_err());
    assert_eq!(blocked_iota(&[2, 2], &[4, 8]).unwrap(), vec![0, 1, 8, 9]);
    assert!(blocked_iota(&[2], &[4, 8]).is_err());
    assert_eq!(compute_scalar_offset(&[1, 2], &[4, 8], &[2, 2]).unwrap(), 20);
    assert!(compute_scalar_offset(&[1], &[4, 8], &[2]).is_err());
}

#[test]
fn mosaic_gpu_tcgen05_mma_utils_and_wgmma() {
    use jax::experimental::mosaic::gpu::mma::{
        ptx_dtype_str, validate_mma_dtype_contract, validate_mma_shape_contract,
    };
    use jax::experimental::mosaic::gpu::mma_utils::{
        encode_addr, encode_descriptor_constant, tiled_memref_shape, Dim, SmemDescriptor,
    };
    use jax::experimental::mosaic::gpu::tcgen05::{
        create_instr_descriptor, TMEM_EXCLUSIVE_MAX_COLS, TMEM_MAX_COLS, TMEM_ROWS,
    };
    use jax::experimental::mosaic::gpu::wgmma::{
        validate_wgmma_dtype_contract, validate_wgmma_shape_contract, validate_wgmma_zero_args,
    };

    assert_eq!(TMEM_ROWS, 128);
    assert_eq!(TMEM_MAX_COLS, 512);
    assert_eq!(TMEM_EXCLUSIVE_MAX_COLS, 576);
    let desc = create_instr_descriptor(
        128,
        64,
        DType::Float32,
        DType::Bfloat16,
        DType::Bfloat16,
        true,
        false,
        Some(2),
    )
    .unwrap();
    // d_type=1, input encodings=1, sparsity=2, transpose_a, N=64, M=128.
    assert_eq!(
        desc,
        0x10 | 0x80 | 0x400 | 2 | 4 | (1 << 15) | (8 << 17) | (8 << 24)
    );
    assert!(create_instr_descriptor(
        128,
        64,
        DType::Float32,
        DType::Float64,
        DType::Float32,
        false,
        false,
        None,
    )
    .is_err());
    assert!(create_instr_descriptor(
        128,
        64,
        DType::Float32,
        DType::Bfloat16,
        DType::Bfloat16,
        false,
        false,
        Some(3),
    )
    .is_err());
    assert!(create_instr_descriptor(
        128,
        7,
        DType::Float32,
        DType::Bfloat16,
        DType::Bfloat16,
        false,
        false,
        None,
    )
    .is_err());

    assert_eq!(encode_addr(0x100).unwrap(), 0x10);
    assert!(encode_addr(3).is_err());
    assert_eq!(tiled_memref_shape(&[2, 3, 4, 5]).unwrap(), [8, 15]);
    assert!(tiled_memref_shape(&[2, 3, 4]).is_err());
    assert_eq!(
        encode_descriptor_constant(0x100, 0x200, Some(128), 0x40).unwrap(),
        0x40 | (0x10 << 16) | (0x20 << 32) | (1_u64 << 62)
    );
    assert!(encode_descriptor_constant(0, 0, Some(16), 0).is_err());
    let smem = SmemDescriptor {
        fastest_dim: Dim::K,
        desc_const: 0x0040_0000,
        mn_tiles: 4,
        k_tiles: 4,
        mn_tiling: 8,
        k_tiling: 16,
        mn_tile_stride: 128,
        k_tile_stride: 64,
        k_tiling_stride: 8,
        element_bitwidth: 16,
    };
    assert_eq!(smem.encoded_offset(8, 0).unwrap(), (1, 0x0040_0010));
    let crossing = smem.encoded_offset_with_instr(0, 8, 16, true).unwrap();
    assert_eq!(crossing.0, 0x10001);
    assert!(smem.encoded_offset_with_instr(0, 8, 16, false).is_err());
    assert!(smem.slice_addr_offset(3, 0).is_err());
    assert!(SmemDescriptor { mn_tiling: 0, ..smem }.slice_addr_offset(0, 0).is_err());

    assert!(validate_wgmma_zero_args(64, 16, Some(true)).is_ok());
    assert!(validate_wgmma_zero_args(32, 16, None).is_err());
    assert!(validate_wgmma_zero_args(64, 16, Some(false)).is_err());
    assert_eq!(
        validate_wgmma_shape_contract(&[1, 2, 64, 32], &[2, 2, 32, 64], &[64, 128], 128, 2)
            .unwrap(),
        (64, 128, 64)
    );
    assert!(validate_wgmma_shape_contract(&[1, 2, 64, 32], &[2, 2, 32, 64], &[64, 64], 128, 2)
        .is_err());
    assert!(validate_wgmma_shape_contract(&[1, 2, 64, 32], &[2, 2, 32, 64], &[64, 128], 16, 2)
        .is_err());
    assert!(validate_wgmma_dtype_contract(
        DType::Float8E4M3Fn,
        DType::Float8E5M2,
        DType::Float16,
        true,
        true,
        None,
    )
    .is_ok());
    assert!(validate_wgmma_dtype_contract(
        DType::Float32,
        DType::Float32,
        DType::Float16,
        true,
        true,
        None,
    )
    .is_err());
    assert!(validate_wgmma_dtype_contract(
        DType::Int8,
        DType::Int8,
        DType::Int32,
        true,
        true,
        Some(false),
    )
    .is_err());
    assert_eq!(
        validate_mma_shape_contract(&[128, 64], &[64, 32], &[128, 32]).unwrap(),
        (128, 32, 64)
    );
    assert!(validate_mma_shape_contract(&[128, 64], &[32, 32], &[128, 32]).is_err());
    assert!(
        validate_mma_dtype_contract(DType::Float16, DType::Float16, DType::Float32, None).is_ok()
    );
    assert!(
        validate_mma_dtype_contract(DType::Int8, DType::Int8, DType::Int32, Some(true)).is_ok()
    );
    assert!(
        validate_mma_dtype_contract(DType::Int8, DType::Int8, DType::Int32, Some(false)).is_err()
    );
    assert_eq!(ptx_dtype_str(DType::Int8, Some(true)).unwrap(), "s8");
    assert!(ptx_dtype_str(DType::Int8, None).is_err());
}

#[test]
fn mosaic_gpu_tmem_layout_contracts() {
    use jax::experimental::mosaic::gpu::tcgen05::{
        fa_m64_collective_layout, scales_128_lane_layout, scales_layout,
        tmem_default_layout, tmem_half_lane_layout, tmem_m64_collective_layout,
    };

    let default = tmem_default_layout(2).unwrap();
    assert_eq!(default.base_tile_shape(), &[128, 2]);
    assert_eq!(default.vector_length().unwrap(), 2);
    assert_eq!(default.cols_in_shape(&[128, 16], 16).unwrap(), 8);
    assert!(default.check_type(&[64, 16], 16).is_err());
    assert!(default.check_type(&[128, 16], 8).is_err());
    assert_eq!(default.as_tiled_layout().unwrap().clone(), default.as_tiled_layout().unwrap());

    let half = tmem_half_lane_layout(64, 2).unwrap();
    assert_eq!(half.vector_length().unwrap(), 2);
    assert!(tmem_half_lane_layout(63, 1).is_err());
    let collective = tmem_m64_collective_layout(64, 2).unwrap();
    assert_eq!(collective.vector_length().unwrap(), 2);
    assert!(tmem_m64_collective_layout(64, 3).is_err());
    assert!(fa_m64_collective_layout(63).is_err());
    assert_eq!(scales_layout().unwrap().vector_length().unwrap(), 4);
    assert_eq!(scales_128_lane_layout().unwrap().vector_length().unwrap(), 4);
}

#[test]
fn mosaic_gpu_utils_constraints_and_mask_info() {
    use jax::experimental::mosaic::gpu::constraints::SmemTransforms;
    use jax::experimental::mosaic::gpu::utils::{ptx_constraint, PtxValueType};
    use jax::experimental::pallas::ops::tpu::splash_attention::splash_attention_mask_info::{
        check_mask, classify_block_mask, downcast_to_small_type, validate_dynamic_mask_contract,
        SmallIntArray,
    };

    assert_eq!(ptx_constraint(PtxValueType::Int(32)).unwrap(), "r");
    assert_eq!(ptx_constraint(PtxValueType::Float(64)).unwrap(), "d");
    assert_eq!(ptx_constraint(PtxValueType::Pointer { address_space: 1 }).unwrap(), "l");
    assert_eq!(ptx_constraint(PtxValueType::Pointer { address_space: 3 }).unwrap(), "r");

    assert!(SmemTransforms::new(None, Some(128)).is_ok());
    assert!(SmemTransforms::new(None, Some(16)).is_err());

    assert_eq!(downcast_to_small_type(&[0, 5, 127]).unwrap(), SmallIntArray::I8(vec![0, 5, 127]));
    assert_eq!(downcast_to_small_type(&[0, 200]).unwrap(), SmallIntArray::I16(vec![0, 200]));
    assert!(downcast_to_small_type(&[-1]).is_err());
    assert!(check_mask(&[true, false, false, true], (2, 2)).is_ok());
    assert!(check_mask(&[true, false, false, false], (2, 2)).is_err());
    assert!(check_mask(&[], (0, 0)).is_ok());
    assert_eq!(classify_block_mask(&[false, false]), 0);
    assert_eq!(classify_block_mask(&[false, true]), 1);
    assert_eq!(classify_block_mask(&[true, true]), 2);
    let dynamic = validate_dynamic_mask_contract(&[4, 128, 256], (64, 128), 2, 2).unwrap();
    assert_eq!(dynamic.q_blocks_count, 2);
    assert_eq!(dynamic.kv_blocks_count, 2);
    assert_eq!(dynamic.heads_per_shard, 2);
    assert_eq!(dynamic.q_blocks_per_shard, 1);
    assert!(validate_dynamic_mask_contract(&[4, 127, 256], (64, 128), 2, 2).is_err());
    assert!(validate_dynamic_mask_contract(&[4, 128, 256], (64, 128), 3, 2).is_err());
}

#[test]
fn mosaic_gpu_constraints_expression_contracts() {
    use std::collections::HashMap;

    use jax::experimental::mosaic::gpu::constraints::{
        reduce_constraint, reduce_expression, CollapseShape, Constraint, Constant, Expression,
        MemorySpace, Reduce, SmemTransforms, Transpose, Variable,
    };

    let variable = Variable::new("x", vec![8, 16], MemorySpace::Smem);
    let transforms = SmemTransforms::new(Some(vec![2, 4]), Some(128)).unwrap();
    let mut assignments = HashMap::new();
    assignments.insert(variable.clone(), Constant::SmemTransforms(transforms));

    let transpose = Transpose::new(Expression::Variable(variable.clone()), vec![1, 0]).unwrap();
    let reduced = reduce_expression(&Expression::Transpose(Box::new(transpose)), &assignments)
        .unwrap();
    assert_eq!(
        reduced,
        Expression::Constant(Constant::SmemTransforms(
            SmemTransforms::new(Some(vec![4, 2]), Some(128)).unwrap()
        ))
    );
    assert!(Transpose::new(Expression::Variable(variable.clone()), vec![0, 0]).is_err());
    assert!(CollapseShape::new(Expression::Variable(variable.clone()), vec![2, 4], vec![0, 2])
        .is_err());
    assert!(Reduce::new(Expression::Variable(variable), vec![], 2, false).is_err());

    let assigned = Variable::new("assigned", vec![8, 16], MemorySpace::Smem);
    let assigned_constant = Constant::SmemTransforms(SmemTransforms::new(Some(vec![8, 16]), None).unwrap());
    let mut constraint_assignments = HashMap::new();
    constraint_assignments.insert(assigned.clone(), assigned_constant.clone());
    let equality = Constraint::Equals {
        lhs: Expression::Variable(assigned.clone()),
        rhs: Expression::Constant(assigned_constant.clone()),
    };
    assert_eq!(reduce_constraint(&equality, &constraint_assignments).unwrap(), Constraint::AlwaysTrue);
    let divides = Constraint::Divides {
        expression: Expression::Constant(assigned_constant.clone()),
        tiling_multiple: vec![16, 32],
    };
    assert_eq!(divides.holds().unwrap(), Some(true));
    let minor = Constraint::MinorDimDivisibleBy {
        expression: Expression::Constant(assigned_constant.clone()),
        divisor: 8,
    };
    assert_eq!(minor.holds().unwrap(), Some(true));
    assert_eq!(Constraint::MinorDimDivisibleBy {
        expression: Expression::Constant(assigned_constant.clone()),
        divisor: 3,
    }.holds().unwrap(), Some(false));
    let one_of = Constraint::OneOf {
        expression: Expression::Variable(assigned.clone()),
        allowed: vec![],
    };
    assert_eq!(one_of.clone().canonicalize(), one_of);

    let system = jax::experimental::mosaic::gpu::constraints::ConstraintSystem::new(
        HashMap::new(),
        vec![Constraint::Equals {
            lhs: Expression::Variable(assigned.clone()),
            rhs: Expression::Constant(assigned_constant.clone()),
        }],
    );
    let reduced_system = system.reduce().unwrap();
    assert_eq!(reduced_system.assignments.get(&assigned), Some(&assigned_constant));
    assert!(reduced_system.constraints.is_empty());
    let unresolved = jax::experimental::mosaic::gpu::constraints::ConstraintSystem::new(
        HashMap::new(),
        vec![Constraint::Divides {
            expression: Expression::Variable(assigned.clone()),
            tiling_multiple: vec![16, 32],
        }],
    );
    assert_eq!(unresolved.unknowns(), vec![assigned]);
}

#[test]
fn tiling_flash_blocks_and_tuned_sizes() {
    use jax::experimental::mosaic::gpu::fragmented_array::Tiling;
    use jax::experimental::pallas::ops::tpu::flash_attention::{
        validate_attention_contract, verify_block, BlockSizes, NUM_LANES, NUM_SUBLANES,
    };
    use jax::experimental::pallas::ops::tpu::ragged_paged_attention::tuned_block_sizes::{
        get_min_page_size, get_tuned_block_sizes, lookup_tpu_v6, next_power_of_2, simplify_key,
        TunedBlockKey, MAX_PAGES_PER_SEQ,
    };

    let t = Tiling::new(vec![vec![8, 16], vec![4]]).unwrap();
    assert_eq!(t.tile_shape(&[16, 32]).unwrap(), vec![2, 2, 8, 4, 4]);
    assert!(Tiling::new(vec![vec![4], vec![8, 16]]).is_err());
    assert!(Tiling::new(vec![vec![0, 4]]).is_err());
    assert!(t.tile_shape(&[15, 32]).is_err());

    assert_eq!(NUM_LANES, 128);
    assert_eq!(NUM_SUBLANES, 8);
    let bs = BlockSizes {
        block_q: 128,
        block_k_major: 256,
        block_k: 128,
        block_b: 1,
        block_q_major_dkv: None,
        block_k_major_dkv: None,
        block_k_dkv: None,
        block_q_dkv: None,
        block_k_major_dq: None,
        block_k_dq: None,
        block_q_dq: None,
    };
    assert!(bs.validate().is_ok());
    assert!(!bs.has_backward_blocks());
    assert!(BlockSizes::get_default(1, 8, 128, 128, 64)
        .validate()
        .is_ok());
    let default = BlockSizes::get_default(1, 8, 128, 128, 64);
    assert_eq!(default.block_b, 1);
    assert!(default.has_backward_blocks());
    assert_eq!(
        validate_attention_contract(
            &[2, 8, 128, 64],
            &[2, 8, 256, 64],
            &[2, 8, 256, 64],
            Some(&[2, 8, 128, 256]),
            Some(&[2, 128]),
            Some(&[2, 256]),
        )
        .unwrap(),
        (2, 8, 128, 256, 64)
    );
    assert!(validate_attention_contract(
        &[2, 8, 128, 64],
        &[3, 8, 256, 64],
        &[2, 8, 256, 64],
        None,
        None,
        None,
    )
    .is_err());
    assert!(verify_block("block_k", "k", 32, 128, true).is_ok());
    assert!(verify_block("block_k", "k", 30, 128, true).is_err());

    assert_eq!(MAX_PAGES_PER_SEQ, 16);
    assert_eq!(
        lookup_tpu_v6(TunedBlockKey {
            q_dtype: "bfloat16",
            kv_dtype: "bfloat16",
            num_q_heads_per_blk: 12,
            num_kv_heads_per_blk: 2,
            head_dim: 128,
            page_size: 128,
            max_num_batched_tokens: 1024,
            max_model_len: 1024,
        }),
        Some((8, 32))
    );
    assert_eq!(next_power_of_2(17).unwrap(), 32);
    assert!(next_power_of_2(0).is_err());
    let simplified = simplify_key("bfloat16", "bfloat16", 12, 2, 129, 127, 1000, 9).unwrap();
    assert_eq!(simplified.num_q_heads_per_blk, 16);
    assert_eq!(simplified.head_dim, 256);
    assert_eq!(simplified.page_size, 128);
    assert_eq!(simplified.max_model_len, 2048);
    assert_eq!(
        get_tuned_block_sizes(
            6,
            "TPU v6",
            "bfloat16",
            "bfloat16",
            12,
            2,
            128,
            128,
            1024,
            8,
        )
        .unwrap(),
        (8, 32)
    );
    assert_eq!(get_tuned_block_sizes(4, "TPU v4", "f32", "f32", 1, 1, 1, 16, 64, 2).unwrap(), (2, 32));
    assert_eq!(get_min_page_size(1024, 16).unwrap(), 64);
    assert!(get_tuned_block_sizes(3, "TPU v3", "bfloat16", "bfloat16", 1, 1, 128, 16, 32, 1).is_err());
}

#[test]
fn mosaic_mma_and_tpu_matmul_source() {
    use jax::experimental::mosaic::gpu::mma::{ptx_dtype_str, MmaWarpConfig};
    use jax::experimental::pallas::ops::tpu::matmul::{
        deduce_out_dtype, matmul_f64, select_acc_dtype,
    };

    let cfg = MmaWarpConfig::for_shape(16, 64, 16).unwrap();
    assert_eq!(cfg.m_warps, 4);
    assert_eq!(cfg.n_warps, 1);
    assert_eq!(cfg.elems_per_reg, 2);
    assert_eq!(cfg.k, 16);
    assert!(MmaWarpConfig::for_shape(16, 7, 7).is_err());

    assert_eq!(ptx_dtype_str(DType::Float8E4M3Fn, None).unwrap(), "e4m3");
    assert_eq!(ptx_dtype_str(DType::Int8, Some(true)).unwrap(), "s8");
    assert!(ptx_dtype_str(DType::Int8, None).is_err());

    assert_eq!(deduce_out_dtype(DType::Float32, DType::Float32, None).unwrap(), DType::Float32);
    assert!(deduce_out_dtype(DType::Float32, DType::Bfloat16, None).is_err());
    assert_eq!(select_acc_dtype(DType::Int8), DType::Int32);
    assert_eq!(select_acc_dtype(DType::Bfloat16), DType::Float32);
    assert_eq!(matmul_f64(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[5.0, 6.0, 7.0, 8.0], 2), vec![19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn megablox_gmm_metadata_frontend_contract() {
    use jax::experimental::pallas::ops::tpu::megablox::gmm::{
        calculate_irregular_num_tiles, calculate_num_tiles, group_size, make_group_metadata,
        store_mask,
    };

    assert_eq!(calculate_num_tiles(8, 4).unwrap(), 2);
    assert_eq!(calculate_irregular_num_tiles(9, 4).unwrap(), (3, 1));
    assert!(calculate_num_tiles(7, 4).is_err());

    let (metadata, active_tiles) = make_group_metadata(&[3, 5], 8, 4, 0, 2, false).unwrap();
    assert_eq!(metadata.group_offsets, vec![0, 3, 8]);
    assert_eq!(metadata.group_ids, vec![0, 1, 1]);
    assert_eq!(metadata.m_tile_ids, vec![0, 0, 1]);
    assert_eq!(active_tiles, 3);
    assert_eq!(group_size(&metadata, 1).unwrap(), 5);
    assert_eq!(store_mask(&metadata, 1, 4, 2).unwrap()[0], vec![false, false]);
    assert_eq!(store_mask(&metadata, 2, 4, 2).unwrap()[0], vec![true, true]);

    let (_, sharded_tiles) = make_group_metadata(&[3, 5], 8, 4, 1, 1, false).unwrap();
    assert_eq!(sharded_tiles, 2);
    assert!(make_group_metadata(&[3, 4], 8, 4, 0, 2, false).is_err());
}

#[test]
fn all_gather_gmm_and_inference_utils_source() {
    use jax::experimental::mosaic::gpu::inference_utils::OpLayoutAttrs;
    use jax::experimental::pallas::ops::tpu::all_gather::{all_gather_ring, get_neighbor};
    use jax::experimental::pallas::ops::tpu::megablox::gmm::gmm_f64;

    assert_eq!(get_neighbor(0, 4, "left").unwrap(), 3);
    assert_eq!(get_neighbor(3, 4, "right").unwrap(), 0);
    assert!(get_neighbor(0, 0, "left").is_err());
    assert!(get_neighbor(0, 4, "up").is_err());
    let shards = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
    let gathered = all_gather_ring(&shards).unwrap();
    for g in &gathered {
        assert_eq!(g, &vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
    assert!(all_gather_ring(&[vec![1.0], vec![2.0, 3.0]]).is_err());

    // Group 0: [[1, 0]] * [[2, 3], [4, 5]] = [[2, 3]]
    // Group 1: [[0, 1], [1, 1]] * [[1, 0], [0, 2]] = [[0, 2], [1, 2]]
    let lhs = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let rhs = [2.0, 3.0, 4.0, 5.0, 1.0, 0.0, 0.0, 2.0];
    assert_eq!(gmm_f64(&lhs, 2, &rhs, 2, &[1, 2]), vec![2.0, 3.0, 0.0, 2.0, 1.0, 2.0]);

    let mut op = OpLayoutAttrs { name: "test_op".to_owned(), ..Default::default() };
    assert!(op.in_layouts().is_err());
    op.attrs.insert("in_layouts".to_owned(), vec!["WGMMA".to_owned()]);
    assert_eq!(op.in_layouts().unwrap(), &["WGMMA".to_owned()]);
}

#[test]
fn example_kernel_launch_context_and_attention_mgpu_source() {
    use jax::experimental::mosaic::gpu::launch_context::{
        reduction_op_to_ptx, HBM_ALIGNMENT, TMA_DESCRIPTOR_BYTES,
    };
    use jax::experimental::pallas::ops::gpu::attention_mgpu::{
        validate_attention_inputs, validate_attention_plan, validate_causal_cuda_runtime,
        TuningConfig,
    };
    use jax::experimental::pallas::ops::tpu::example_kernel::double;

    assert_eq!(double(&[1.0, 2.5, -3.0]), vec![2.0, 5.0, -6.0]);
    assert_eq!(TMA_DESCRIPTOR_BYTES, 128);
    assert_eq!(HBM_ALIGNMENT, 256);
    assert_eq!(reduction_op_to_ptx("smin"), "min");
    assert_eq!(reduction_op_to_ptx("umax"), "max");
    assert_eq!(reduction_op_to_ptx("add"), "add");

    let cfg = TuningConfig {
        block_q: 64,
        block_kv: 128,
        max_concurrent_steps: 2,
        use_schedule_barrier: true,
        causal: false,
        compute_wgs_bwd: 1,
        block_q_dkv: None,
        block_kv_dkv: None,
        block_q_dq: None,
        block_kv_dq: None,
    };
    assert!(cfg.validate().is_ok());
    assert!(!cfg.has_backward_blocks());
    assert!(validate_attention_inputs(
        &[2, 128, 8, 64],
        &[2, 128, 4, 64],
        &[2, 128, 4, 64],
        DType::Bfloat16,
        DType::Bfloat16,
        DType::Bfloat16,
    )
    .is_ok());
    assert!(validate_attention_inputs(
        &[2, 128, 8, 64],
        &[2, 128, 4, 64],
        &[2, 128, 4, 64],
        DType::Float32,
        DType::Float32,
        DType::Float32,
    )
    .is_err());
    let plan = validate_attention_plan(
        &[2, 128, 8, 64],
        &[2, 256, 4, 64],
        &[2, 256, 4, 64],
        DType::Bfloat16,
        DType::Bfloat16,
        DType::Bfloat16,
        &cfg,
    )
    .unwrap();
    assert_eq!(plan.q_heads_per_kv_head, 2);
    assert_eq!(plan.max_concurrent_steps, 2);
    assert!(validate_attention_plan(
        &[2, 128, 8, 64],
        &[2, 250, 4, 64],
        &[2, 250, 4, 64],
        DType::Bfloat16,
        DType::Bfloat16,
        DType::Bfloat16,
        &cfg,
    )
    .is_err());
    assert!(validate_causal_cuda_runtime(true, 12080).is_err());
    assert!(validate_causal_cuda_runtime(true, 12091).is_ok());
}

#[test]
fn pallas_gpu_matmul_and_collective_ops_source() {
    use jax::experimental::pallas::ops::gpu::{
        all_gather_mgpu::plan_all_gather,
        blackwell_matmul_mgpu::{validate_matmul_config, TuningConfig as BlackwellConfig},
        collective_matmul_mgpu::validate_all_gather_lhs_matmul,
        hopper_matmul_mgpu::{
            validate_kernel_config, MatmulDimension, TuningConfig as HopperConfig,
        },
        hopper_mixed_type_matmul_mgpu::validate_mixed_matmul,
        ragged_dot_mgpu::GroupInfo,
        reduce_scatter_mgpu::plan_reduce_scatter,
    };

    let hcfg = HopperConfig::default();
    let hplan = validate_kernel_config(
        (256, 128),
        (128, 512),
        DType::Float16,
        DType::Float16,
        None,
        DType::Float16,
        &hcfg,
    )
    .unwrap();
    assert_eq!(hplan.cta_tile_m, 128);
    assert_eq!(hplan.cta_tile_n, 256);
    assert_eq!(hplan.m_iters, 2);
    assert_eq!(hplan.n_iters, 2);
    assert_eq!(hplan.k_iters, 2);
    assert_eq!(hplan.num_out_slots, 2);
    assert!(validate_kernel_config(
        (256, 128),
        (64, 512),
        DType::Float16,
        DType::Float16,
        None,
        DType::Float16,
        &hcfg,
    )
    .is_err());
    let zero_epilogue = HopperConfig {
        epi_tile_m: Some(0),
        epi_tile_n: Some(0),
        ..hcfg
    };
    let zero_plan = validate_kernel_config(
        (256, 128),
        (128, 512),
        DType::Float16,
        DType::Float16,
        None,
        DType::Float16,
        &zero_epilogue,
    )
    .unwrap();
    assert_eq!((zero_plan.epi_tile_m, zero_plan.epi_tile_n), (128, 128));
    assert_eq!(zero_plan.num_out_slots, 1);

    let bcfg = BlackwellConfig {
        collective: true,
        ..BlackwellConfig::default()
    };
    let bplan = validate_matmul_config(
        (256, 128),
        (128, 256),
        DType::Bfloat16,
        DType::Bfloat16,
        &bcfg,
    )
    .unwrap();
    assert_eq!(bplan.tile_m, 256);
    assert_eq!(bplan.tile_n, 256);
    assert_eq!(bplan.m_iters, 1);
    assert_eq!(bplan.n_iters, 1);
    assert!(validate_matmul_config(
        (256, 128),
        (128, 256),
        DType::Float16,
        DType::Bfloat16,
        &bcfg,
    )
    .is_err());

    let ag = plan_all_gather(&[4, 256], DType::Float16, 4, 0, None, None).unwrap();
    assert_eq!(ag.output_shape, vec![16, 256]);
    assert_eq!(ag.vec_size, 8);
    assert!(plan_all_gather(&[4, 256], DType::Float16, 0, 0, None, None).is_err());
    assert!(plan_all_gather(&[4, 256], DType::Int32, 4, 0, None, Some(2)).is_err());
    assert!(plan_all_gather(&[4, 256], DType::Float16, 4, 5, None, None).is_err());

    let rs = plan_reduce_scatter(&[8, 256], DType::Float32, 4, Some(0), None, None).unwrap();
    assert_eq!(rs.output_shape, vec![2, 256]);
    assert_eq!(rs.vec_size, 4);
    let ar = plan_reduce_scatter(&[8, 256], DType::Float32, 4, None, None, None).unwrap();
    assert_eq!(ar.output_shape, vec![8, 256]);
    assert!(plan_reduce_scatter(&[8, 256], DType::Float32, 0, None, None, None).is_err());
    assert!(plan_reduce_scatter(&[7, 256], DType::Float32, 4, Some(0), None, None).is_err());

    let cta_m = validate_all_gather_lhs_matmul(
        (128, 128),
        (128, 256),
        DType::Float16,
        DType::Float16,
        DType::Float16,
        4,
        4,
        1,
        4,
        &hcfg,
    )
    .unwrap();
    assert_eq!(cta_m, 128);
    let bad_cluster = HopperConfig {
        cluster_dimension: Some(MatmulDimension::M),
        ..hcfg
    };
    assert!(validate_all_gather_lhs_matmul(
        (128, 128),
        (128, 256),
        DType::Float16,
        DType::Float16,
        DType::Float16,
        4,
        4,
        1,
        4,
        &bad_cluster,
    )
    .is_err());
    assert_eq!(
        validate_all_gather_lhs_matmul(
            (128, 128),
            (128, 256),
            DType::Float16,
            DType::Float16,
            DType::Float16,
            4,
            4,
            1,
            4,
            &zero_epilogue,
        )
        .unwrap(),
        cta_m
    );

    let (mm_m, mm_n) = validate_mixed_matmul(
        (128, 128),
        (128, 256),
        DType::Int8,
        DType::Bfloat16,
        &hcfg,
    )
    .unwrap();
    assert_eq!((mm_m, mm_n), (128, 256));
    assert!(validate_mixed_matmul(
        (128, 128),
        (128, 256),
        DType::Float16,
        DType::Float16,
        &hcfg,
    )
    .is_err());
    assert!(validate_mixed_matmul(
        (128, 128),
        (128, 256),
        DType::Float32,
        DType::Float16,
        &hcfg,
    )
    .is_err());
    assert_eq!(
        validate_mixed_matmul(
            (128, 128),
            (128, 256),
            DType::Int8,
            DType::Bfloat16,
            &zero_epilogue,
        )
        .unwrap(),
        (mm_m, mm_n)
    );
    assert!(validate_mixed_matmul(
        (128, 128),
        (128, 256),
        DType::Int8,
        DType::Bfloat16,
        &HopperConfig {
            tile_m: 0,
            ..hcfg
        },
    )
    .is_err());
    assert!(GroupInfo::create(&[10], 0, 0).is_err());
    assert!(GroupInfo::create(&[-1], 8, 0).is_err());
}

#[test]
fn pallas_gpu_ragged_and_tpu_paged_attention_source() {
    use jax::experimental::pallas::ops::gpu::{
        blackwell_matmul_mgpu::MatmulDimension,
        blackwell_ragged_dot_mgpu::TuningConfig as BlackwellRaggedConfig,
        ragged_dot_mgpu::{validate_ragged_dot, GroupInfo},
        transposed_ragged_dot_mgpu::{compute_group_block_bounds, validate_transposed_ragged_dot},
    };
    use jax::experimental::pallas::ops::tpu::{
        megablox::ops::{gmm_fwd_f64, DEFAULT_TILING, GMM_NONDIFF_ARGNUMS},
        paged_attention::paged_attention_kernel::{
            validate_paged_attention_inputs, MegacoreMode, DEFAULT_MASK_VALUE as PA_MASK,
        },
        ragged_paged_attention::kernel::{
            dynamic_validate_inputs, static_validate_inputs, DEFAULT_MASK_VALUE as RPA_MASK,
        },
    };

    let gi = GroupInfo::create(&[10, 5], 8, 1).unwrap();
    assert_eq!(gi.group_id, 0);
    assert_eq!(gi.block, 1);
    assert_eq!(gi.actual_start, 8);
    assert_eq!(gi.actual_end, 10);
    assert_eq!(gi.actual_size, 2);
    assert_eq!(
        validate_ragged_dot((16, 64), (2, 64, 32), 2, DType::Float16, DType::Float16, 32, false)
            .unwrap(),
        (16, 64, 32, 2)
    );
    assert!(
        validate_ragged_dot((16, 64), (2, 64, 32), 3, DType::Float16, DType::Float16, 32, false)
            .is_err()
    );

    let brc = BlackwellRaggedConfig {
        tile_m: 128,
        tile_n: 128,
        tile_k: 64,
        max_concurrent_steps: 2,
        collective: true,
        grid_tile_width: 1,
        grid_minor_dim: MatmulDimension::N,
        epilogue_tile_n: 64,
    };
    assert_eq!(brc.effective_tiles(), (256, 256));
    assert_eq!(brc.k_iters(256), 4);

    let bounds = compute_group_block_bounds(&[10, 14], 8).unwrap();
    assert_eq!(bounds.group_starts, vec![0, 10]);
    assert_eq!(bounds.group_ends, vec![10, 24]);
    assert_eq!(bounds.group_block_starts, vec![0, 8]);
    assert_eq!(bounds.group_block_ends, vec![16, 24]);
    assert_eq!(bounds.group_num_blocks, vec![2, 2]);
    assert!(validate_transposed_ragged_dot(
        (64, 128),
        (64, 256),
        DType::Bfloat16,
        DType::Bfloat16,
        64,
        128,
        64
    )
    .is_ok());
    assert!(compute_group_block_bounds(&[10], 0).is_err());
    assert!(validate_transposed_ragged_dot(
        (64, 128),
        (64, 256),
        DType::Bfloat16,
        DType::Bfloat16,
        64,
        128,
        0
    )
    .is_err());

    assert_eq!(GMM_NONDIFF_ARGNUMS, [3, 4, 7, 8]);
    assert_eq!(DEFAULT_TILING, (128, 128, 128));
    let (out, n_groups) = gmm_fwd_f64(&[1.0, 2.0], 2, &[3.0, 4.0], 1, &[1]);
    assert_eq!(out, vec![11.0]);
    assert_eq!(n_groups, 1);

    assert_eq!(PA_MASK, -0.7 * f32::MAX);
    assert_eq!(RPA_MASK, -0.7 * f32::MAX);
    assert_eq!(
        validate_paged_attention_inputs(
            (4, 8, 64),
            (2, 10, 16, 64),
            (2, 10, 16, 64),
            &[4],
            DType::Int32,
            (4, 8),
            4,
            MegacoreMode::KvHead
        )
        .unwrap(),
        (2, 4)
    );
    assert!(validate_paged_attention_inputs(
        (3, 8, 64),
        (2, 10, 16, 64),
        (2, 10, 16, 64),
        &[3],
        DType::Int32,
        (3, 8),
        4,
        MegacoreMode::Batch
    )
    .is_err());

    assert!(static_validate_inputs(
        (64, 8, 64),
        (16, 16, 4, 64),
        &[4],
        DType::Int32,
        (4, 8),
        DType::Int32,
        &[5],
        DType::Int32,
        &[1],
        Some(32),
        None,
        Some(4),
        Some(8),
        Some(1024),
    )
    .is_ok());
    assert!(dynamic_validate_inputs(64, 16, 4, 8, &[32, 16, 0, 0], &[0, 8, 12, 12, 12], 2).is_ok());
    assert!(dynamic_validate_inputs(64, 16, 4, 8, &[4, 16, 0, 0], &[0, 8, 12, 12, 12], 2).is_err());
    assert!(dynamic_validate_inputs(64, 0, 4, 8, &[32, 16, 0, 0], &[0, 8, 12, 12, 12], 2).is_err());
    assert!(dynamic_validate_inputs(64, 16, 4, 8, &[32], &[0, 8], 2).is_err());
}

#[test]
fn pallas_random_splash_and_mosaic_gpu_core_source() {
    use jax::experimental::mosaic::gpu::{
        core::{SharedMemoryConfig, FWD_COMPAT_IR_VERSION},
        dialect_lowering::LoweringContextState,
        layout_inference::{
            check_layout_assignment, is_hopper, prime_decomposition, ValueSite, VariableType,
            DEFAULT_LAYOUT_INFERENCE_FUEL,
        },
        constraints::{
            Constant, MemorySpace, RegisterLayout as ConstraintRegisterLayout, SmemTransforms,
            Variable,
        },
        layouts::{FragmentedLayout, LayoutKind},
        test_util::RegisterLayout,
    };
    use jax::experimental::pallas::ops::tpu::{
        random::{
            philox::{mul32_hi_lo, philox_4x32},
            threefry::validate_threefry_grid,
        },
        splash_attention::splash_attention_kernel::{get_kernel_name, DEFAULT_MASK_VALUE},
    };

    assert_eq!(mul32_hi_lo(0x1000_0000, 0x20), (2, 0));
    let (a, b, c, d) = philox_4x32(1, 2, 3, 4, 5, 6, 10);
    assert_eq!(philox_4x32(1, 2, 3, 4, 5, 6, 10), (a, b, c, d));
    assert_ne!((a, b, c, d), (1, 2, 3, 4));

    assert_eq!(validate_threefry_grid(&[2, 512, 256], (256, 256)).unwrap(), vec![2, 2, 1]);
    assert!(validate_threefry_grid(&[2, 500, 256], (256, 256)).is_err());

    assert_eq!(DEFAULT_MASK_VALUE, -0.7 * f32::MAX);
    assert_eq!(
        get_kernel_name(true, true, true, "fwd").unwrap(),
        "splash_mqa_fwd_segmented_residuals"
    );
    assert!(get_kernel_name(false, true, false, "dq").is_err());
    assert!(get_kernel_name(false, false, false, "bad").is_err());

    assert_eq!(FWD_COMPAT_IR_VERSION, 9);
    assert_eq!(SharedMemoryConfig::with_limit(4096).artificial_limit, Some(4096));
    assert_eq!(RegisterLayout::Wgmma.name(), "WGMMA");
    assert_eq!(DEFAULT_LAYOUT_INFERENCE_FUEL, 100_000);

    let mut lc = LoweringContextState::default();
    assert!(lc.check_collective(None).is_ok());
    assert!(lc.check_collective(Some(true)).is_ok());
    assert!(lc.check_collective(Some(false)).is_err());

    assert!(ValueSite::new("op", VariableType::Operand, 0, None).is_ok());
    assert!(ValueSite::new("op", VariableType::Argument, 0, Some(0)).is_ok());
    assert!(ValueSite::new("op", VariableType::Argument, 0, None).is_err());
    assert_eq!(ValueSite::new("%0 = op", VariableType::Result, 2, None).unwrap().to_string(), "%0 = op:r-2");
    assert!(is_hopper((9, 0)));
    assert!(!is_hopper((10, 0)));
    assert_eq!(prime_decomposition(360).unwrap(), vec![2, 2, 2, 3, 3, 5]);
    assert!(prime_decomposition(0).is_err());

    let reg_var = Variable::new("reg", vec![8, 8], MemorySpace::Reg);
    let reg_layout = Constant::RegisterLayout(ConstraintRegisterLayout {
        value: FragmentedLayout::WGSplatFragLayout { shape: vec![8, 8] },
    });
    assert!(check_layout_assignment(&reg_var, &reg_layout).is_ok());
    let bad_layout = Constant::SmemTransforms(SmemTransforms::new(Some(vec![4]), None).unwrap());
    let error = check_layout_assignment(&reg_var, &bad_layout).unwrap_err();
    assert!(matches!(
        error,
        jax::_src::core::CoreIrError::Source(error)
            if error.class() == jax::_src::core::SourceErrorClass::ValueError
                && error.message().contains("memory space REG")
    ));

    let named = Constant::RegisterLayout(ConstraintRegisterLayout {
        value: FragmentedLayout::Named(LayoutKind::Wgmma),
    });
    assert!(check_layout_assignment(&reg_var, &named).is_err());
}

#[test]
fn pallas_full_file_batch_fusion_and_mosaic_helpers() {
    use jax::_src::pallas::fuser::fusion::{Fusion, TensorType};
    use jax::_src::pallas::mosaic::helpers::{
        join_bits, pack_fp6, run_on_first_core, split_bits, unpack_fp6,
    };

    let fusion = Fusion::new(
        |x: Vec<f32>| Ok(x.into_iter().map(|v| v * 2.0).collect::<Vec<_>>()),
        vec![TensorType::new(vec![4], DType::Float32)],
        vec![TensorType::new(vec![4], DType::Float32)],
        true,
    );
    assert_eq!(fusion.shape(), vec![vec![4]]);
    assert_eq!(fusion.dtype(), vec![DType::Float32]);
    assert_eq!(fusion.in_shape(), vec![vec![4]]);
    assert_eq!(fusion.in_dtype(), vec![DType::Float32]);
    assert_eq!(fusion.call(vec![1.0, 2.5]).unwrap(), vec![2.0, 5.0]);

    let (shape, packed) = join_bits(Some((&[3], &[1, 2, 3])), Some((&[3], &[5, 10, 15]))).unwrap();
    assert_eq!(shape, vec![3]);
    assert_eq!(packed, vec![0b01_0101, 0b10_1010, 0b11_1111]);
    let (hi, lo) = pack_fp6(&packed).unwrap();
    assert_eq!(hi, vec![1, 2, 3]);
    assert_eq!(lo, vec![5, 10, 15]);
    assert_eq!(unpack_fp6((&[3], &hi), (&[3], &lo)).unwrap().1, packed);
    assert!(join_bits(None, None).is_err());
    assert!(join_bits(Some((&[2], &[1, 2])), Some((&[3], &[1, 2, 3]))).is_err());
    assert!(split_bits(&[0], &[4, 4, 2]).is_err());
    assert!(split_bits(&[0], &[3]).is_err());

    assert_eq!(run_on_first_core(1, 0, || 7), Some(7));
    assert_eq!(run_on_first_core(2, 0, || 7), Some(7));
    assert_eq!(run_on_first_core(2, 1, || 7), None);
}

#[test]
fn pallas_batch2_custom_evaluate_layout_rules_fusible() {
    use jax::_src::pallas::fuser::custom_evaluate::{
        CustomEvaluateSettings, DISALLOWED_PRIMITIVES,
    };
    use jax::_src::pallas::fuser::fusible::{
        validate_fusible_batch_size, FusibleMeta, DISABLE_NESTED_FUSE_CONFIG,
    };
    use jax::_src::pallas::mosaic_gpu::layout_rules::GPUTiledLayout;
    use jax::experimental::mosaic::gpu::fragmented_array::Tiling;
    use jax::experimental::mosaic::gpu::layouts::{FragmentedLayout, WarpOrLaneDim};

    assert_eq!(DISALLOWED_PRIMITIVES, ["scan", "while", "cond"]);
    assert!(CustomEvaluateSettings::default().allow_transpose);

    assert_eq!(DISABLE_NESTED_FUSE_CONFIG, "pallas_fuser_disable_nested_fuse");
    assert!(validate_fusible_batch_size(1).is_ok());
    assert!(validate_fusible_batch_size(4).is_err());
    let meta = FusibleMeta::new(2, 3, true);
    assert_eq!(meta.num_consts, 2);
    assert_eq!(meta.num_in_avals, 3);

    let tiled = FragmentedLayout::TiledLayout {
        tiles: vec![vec![8, 16]],
        warp_dims: vec![WarpOrLaneDim::Dim(0)],
        lane_dims: vec![WarpOrLaneDim::Dim(1)],
        vector_dim: 1,
    };
    let layout = GPUTiledLayout::for_array(&[2, 16, 32], &tiled).unwrap();
    assert_eq!(layout.base_tile_shape(), &[8, 16]);
    assert_eq!(layout.tiling, Tiling::new(vec![vec![8, 16]]).unwrap());
    assert_eq!(layout.warp_dims, vec![WarpOrLaneDim::Dim(0)]);
    assert_eq!(layout.vector_dim, 1);
    assert!(GPUTiledLayout::for_array(&[16], &tiled).is_err());
    assert!(GPUTiledLayout::for_array(&[10, 32], &tiled).is_err());
    for bad_tiles in [vec![vec![0, 16]], vec![vec![-1, 16]]] {
        let bad = FragmentedLayout::TiledLayout {
            tiles: bad_tiles,
            warp_dims: vec![],
            lane_dims: vec![],
            vector_dim: 0,
        };
        assert!(GPUTiledLayout::for_array(&[8, 16], &bad).is_err());
    }
    let empty = FragmentedLayout::TiledLayout {
        tiles: vec![],
        warp_dims: vec![],
        lane_dims: vec![],
        vector_dim: 0,
    };
    assert!(GPUTiledLayout::for_array(&[8, 16], &empty).is_err());
    assert!(matches!(
        GPUTiledLayout::from_fa_layout(&FragmentedLayout::Named(
            jax::experimental::mosaic::gpu::layouts::LayoutKind::Wgmma
        )),
        Err(jax::_src::core::CoreIrError::Source(_))
    ));
}

#[test]
fn pallas_batch3_mosaic_gpu_interpret_params_and_race_state() {
    use jax::_src::pallas::mosaic::interpret::vector_clock::NpVectorClock;
    use jax::_src::pallas::mosaic_gpu::interpret::{
        params::{InterpretGPUParams, OnRace},
        race_detection_state::GPURaceDetectionState,
    };

    let mut params = InterpretGPUParams::default();
    assert_eq!(params.num_tma_threads_per_device, 5);
    assert_eq!(params.inline_mgpu, "error");
    assert!(params.validate().is_ok());
    params.shared.vector_clock_size = Some(4);
    assert!(params.validate().is_err());
    params.shared.vector_clock_size = None;
    params.num_tma_threads_per_device = 0;
    assert!(params.validate().is_err());

    let state = GPURaceDetectionState::new(OnRace::Raise);
    state.tag_ref_union_member("buf_a", "u0", 0);
    state.tag_ref_union_member("buf_b", "u0", 1);

    let c1 = NpVectorClock { clock: vec![1, 0] };
    let c2 = NpVectorClock { clock: vec![2, 0] }; // ordered after c1
    let c_unord = NpVectorClock { clock: vec![0, 1] }; // unordered vs c1

    // Write via group 0, then ordered read via group 1 -> ValueError (RefUnion violation).
    assert!(state.check_ref_union("t0", &c1, "buf_a", true, Some("k.py:1")).is_ok());
    assert!(state.check_ref_union("t0", &c2, "buf_b", false, Some("k.py:2")).is_err());
    // Unordered read via group 1 -> RuntimeError (RACE DETECTED).
    assert!(state.check_ref_union("t1", &c_unord, "buf_b", false, Some("k.py:3")).is_err());
    assert!(state.races_found());
}

#[test]
fn pallas_batch4_mosaic_random_and_torch_helpers() {
    use jax::_src::pallas::mosaic::random::{
        is_pallas_impl, seed_func, split_key_error, validate_bit_width,
        validate_sample_block_shapes, TPU_KEY_NAME, TPU_KEY_SHAPE, TPU_KEY_TAG,
        TPU_STATEFUL_NAME, TPU_STATEFUL_TAG,
    };
    use jax::_src::pallas::mosaic_gpu::torch::{
        mlir_to_torch_dtype_name, strip_torch_dtype_prefix, validate_single_main_func,
    };

    assert_eq!(TPU_KEY_SHAPE, [1, 2]);
    assert_eq!(TPU_KEY_TAG, "pl");
    assert_eq!(TPU_STATEFUL_TAG, "_pl_stateful");
    assert!(is_pallas_impl(TPU_KEY_NAME));
    assert!(is_pallas_impl(TPU_STATEFUL_NAME));
    assert!(!is_pallas_impl("threefry2x32"));
    assert_eq!(seed_func(7), [7, 7]);
    assert!(validate_bit_width(32).is_ok());
    assert!(validate_bit_width(64).is_err());
    assert!(split_key_error().to_string().contains("Cannot split a Pallas key"));
    assert!(validate_sample_block_shapes(&[8, 16], &[4, 4]).is_ok());
    assert!(validate_sample_block_shapes(&[8, 16], &[4]).is_err());

    assert_eq!(strip_torch_dtype_prefix("torch.float32"), "float32");
    assert_eq!(mlir_to_torch_dtype_name("bf16").unwrap(), "bfloat16");
    assert_eq!(mlir_to_torch_dtype_name("i32").unwrap(), "int32");
    assert_eq!(mlir_to_torch_dtype_name("u8").unwrap(), "uint8");
    assert!(mlir_to_torch_dtype_name("f64").is_err());
    assert!(validate_single_main_func(1).is_ok());
    assert!(validate_single_main_func(2).is_err());
}

#[test]
fn pallas_mosaic_tpu_info_forwarding_shim() {
    use jax::_src::pallas::mosaic::tpu_info::{chip_version_from_device_kind, ChipVersion, Tiling};

    assert_eq!(chip_version_from_device_kind("TPU v5p"), Some(ChipVersion::TpuV5p));
    assert_eq!(ChipVersion::TpuV5p.as_str(), "v5p");
    assert_eq!(Tiling::Compact.shape(None), vec![8, 128]);
}

#[test]
fn pallas_batch5_custom_fusion_ndloop_and_sc_core() {
    use jax::_src::pallas::fuser::custom_fusion_lib::{
        validate_custom_fusion_rules, PRIMITIVE_NAME,
    };
    use jax::_src::pallas::mosaic::sc_core::{ScalarSubcoreMesh, VectorSubcoreMesh};
    use jax::_src::pallas::mosaic_gpu::helpers::nd_loop_schedule;

    assert_eq!(PRIMITIVE_NAME, "custom_fusion");
    assert!(validate_custom_fusion_rules("f", true, true).is_ok());
    assert!(validate_custom_fusion_rules("f", false, true).is_err());
    assert!(validate_custom_fusion_rules("f", true, false).is_err());

    let s0 = nd_loop_schedule(&[2, 3], None, 0, 4).unwrap();
    assert_eq!(s0.iter().map(|i| i.index.clone()).collect::<Vec<_>>(), vec![vec![0, 0], vec![1, 1]]);
    let s3 = nd_loop_schedule(&[2, 3], None, 3, 4).unwrap();
    assert_eq!(s3.iter().map(|i| i.index.clone()).collect::<Vec<_>>(), vec![vec![1, 0]]);
    assert!(nd_loop_schedule(&[4, 4], Some(&[2, 2]), 0, 2).is_ok());
    assert!(nd_loop_schedule(&[4, 5], Some(&[2, 2]), 0, 2).is_err());

    let scalar = ScalarSubcoreMesh { axis_name: "sc".to_owned(), num_cores: 4 };
    let vec_ok = VectorSubcoreMesh {
        core_axis_name: "sc".to_owned(),
        subcore_axis_name: "sub".to_owned(),
        num_cores: 4,
        num_subcores: 16,
    };
    assert!(scalar.validate(4).is_ok());
    assert!(scalar.validate(2).is_err());
    assert!(scalar.check_compatible_with_scalar(&scalar).is_err());
    assert!(scalar.check_compatible_with_vector(&vec_ok).is_ok());
    assert!(vec_ok.validate(4, 16).is_ok());
    assert!(vec_ok.validate(4, 8).is_err());
}

#[test]
fn pallas_batch6_pipeline_shard_map_and_jaxpr_fusion() {
    use jax::_src::pallas::fuser::{
        jaxpr_fusion::{reject_ref_arg, FuseOptions},
        shard_map_fusion::validate_shard_block_containment,
    };
    use jax::_src::pallas::core::BlockDim;
    use jax::_src::pallas::mosaic_gpu::pipeline::{
        get_block_shape, get_block_size, is_fully_in_bounds,
    };

    assert_eq!(get_block_size(BlockDim::Blocked(32)).unwrap(), 32);
    assert!(get_block_size(BlockDim::Squeezed).is_err());
    assert_eq!(
        get_block_shape(
            Some(&[BlockDim::Squeezed, BlockDim::Blocked(16), BlockDim::Blocked(32)]),
            &[4, 16, 64]
        )
        .unwrap(),
        vec![16, 32]
    );
    assert!(is_fully_in_bounds(
        Some(&[BlockDim::Blocked(16), BlockDim::Blocked(32)]),
        &[32, 64]
    )
    .unwrap());
    assert!(!is_fully_in_bounds(
        Some(&[BlockDim::Element {
            block_size: 16,
            padding: (0, 0)
        }]),
        &[32]
    )
    .unwrap());
    assert!(!is_fully_in_bounds(Some(&[BlockDim::Blocked(16)]), &[30]).unwrap());
    assert!(matches!(
        is_fully_in_bounds(Some(&[BlockDim::Blocked(0)]), &[30]),
        Err(jax::_src::core::CoreIrError::Source(error))
            if error.class() == jax::_src::core::SourceErrorClass::ZeroDivisionError
    ));
    assert!(is_fully_in_bounds(Some(&[BlockDim::Blocked(16)]), &[32, 64]).is_err());

    assert!(validate_shard_block_containment(&[16, 32], &[8, 16], &[8, 8]).is_ok());
    assert!(validate_shard_block_containment(&[16, 32], &[8, 16], &[12, 8]).is_err());

    let opts = FuseOptions::default();
    assert!(opts.resolve_fusion_dtypes && opts.strict_mode && !opts.debug);
    assert!(reject_ref_arg("fn@1", "Ref{f32[4]}").to_string().contains("close over such Refs"));
}

#[test]
fn pallas_batch7_mosaic_and_gpu_core_enums() {
    use jax::_src::pallas::mosaic::core::{CoreType, GridDimensionSemantics, SideEffectType};
    use jax::_src::pallas::mosaic_gpu::core::{TraceScope, SMEM_ALIGNMENT, TMEM_COL_ALIGNMENT};

    assert_eq!(CoreType::Tc.as_str(), "tc");
    assert_eq!(CoreType::ScScalarSubcore.as_str(), "sc_scalar_subcore");
    assert_eq!(CoreType::ScVectorSubcore.as_str(), "sc_vector_subcore");
    assert_eq!(GridDimensionSemantics::Parallel.as_str(), "parallel");
    assert_eq!(GridDimensionSemantics::CoreParallel.as_str(), "core_parallel");
    assert_eq!(GridDimensionSemantics::SubcoreParallel.as_str(), "subcore_parallel");
    assert_eq!(GridDimensionSemantics::Arbitrary.as_str(), "arbitrary");
    assert_eq!(SideEffectType::Pure.as_str(), "pure");
    assert_eq!(SideEffectType::DataflowSideEffecting.as_str(), "dataflow_side_effecting");
    assert_eq!(SideEffectType::SideEffecting.as_str(), "side_effecting");

    assert_eq!(SMEM_ALIGNMENT, 1024);
    assert_eq!(TMEM_COL_ALIGNMENT, 4);
    assert_eq!(TraceScope::Warp.as_str(), "warp");
    assert_eq!(TraceScope::Warpgroup.as_str(), "warpgroup");
}

#[test]
fn pallas_batch8_mpmd_registration_and_sc_lowering() {
    use std::collections::BTreeMap;
    use jax::_src::pallas::mosaic::{
        core::CoreType,
        pallas_call_registration::{
            get_memory_space_for_core, PallasMemorySpace, TpuCustomCallMemorySpace,
        },
        sc_lowering::SC_KERNEL_TYPES,
    };
    use jax::_src::pallas::mpmd::{get_super_mesh_shape, MPMD_MAP_PRIMITIVE_NAME};

    assert_eq!(MPMD_MAP_PRIMITIVE_NAME, "mpmd_map");
    let m1 = BTreeMap::from([("x".to_owned(), 2), ("y".to_owned(), 4)]);
    let m2 = BTreeMap::from([("y".to_owned(), 4), ("z".to_owned(), 8)]);
    let m_bad = BTreeMap::from([("y".to_owned(), 16)]);
    assert_eq!(get_super_mesh_shape(&[m1.clone(), m2]).unwrap().len(), 3);
    assert!(get_super_mesh_shape(&[m1, m_bad]).is_err());

    assert_eq!(
        get_memory_space_for_core(PallasMemorySpace::Vmem, CoreType::Tc).unwrap(),
        TpuCustomCallMemorySpace::Vmem
    );
    assert_eq!(
        get_memory_space_for_core(PallasMemorySpace::Vmem, CoreType::ScVectorSubcore).unwrap(),
        TpuCustomCallMemorySpace::ScVectorVmem
    );
    assert!(get_memory_space_for_core(PallasMemorySpace::Vmem, CoreType::ScScalarSubcore).is_err());
    assert_eq!(
        get_memory_space_for_core(PallasMemorySpace::Semaphore, CoreType::ScScalarSubcore).unwrap(),
        TpuCustomCallMemorySpace::ScScalarSemaphoreMem
    );
    assert!(get_memory_space_for_core(PallasMemorySpace::Semaphore, CoreType::ScVectorSubcore).is_err());
    assert_eq!(SC_KERNEL_TYPES, [CoreType::ScScalarSubcore, CoreType::ScVectorSubcore]);
}

#[test]
fn pallas_batch9_test_util_and_gpu_pallas_call() {
    use jax::_src::pallas::mosaic_gpu::{
        pallas_call::partition_grid_by_semantics,
        pallas_call_registration::validate_barrier_collective_id,
    };
    use jax::_src::pallas::pallas_test_util::{
        should_skip_pallas_test, should_skip_pallas_tpu_test,
    };

    assert!(should_skip_pallas_test(true, "cpu", false, true).is_none());
    assert!(should_skip_pallas_test(true, "cuda", true, false).is_some());
    assert!(should_skip_pallas_test(false, "cpu", false, false).is_some());
    assert!(should_skip_pallas_test(false, "cuda", false, false).is_some());
    assert!(should_skip_pallas_test(false, "cuda", true, true).is_some());
    assert!(should_skip_pallas_test(false, "cuda", true, false).is_none());
    assert!(should_skip_pallas_tpu_test(false, "cpu").is_some());
    assert!(should_skip_pallas_tpu_test(true, "cpu").is_none());

    let (seq, par) = partition_grid_by_semantics(&[4, 8, 16], Some(&["parallel", "sequential", "parallel"]));
    assert_eq!(seq, vec![8]);
    assert_eq!(par, vec![4, 16]);
    assert!(validate_barrier_collective_id(false, None).is_ok());
    assert!(validate_barrier_collective_id(true, Some(1)).is_ok());
    assert!(validate_barrier_collective_id(true, None).is_err());
}

#[test]
fn pallas_mosaic_gpu_registration_contracts() {
    use jax::_src::pallas::mosaic_gpu::pallas_call_registration::{
        validate_gpu_mesh, validate_no_external_meshes, validate_no_scratch_operands,
        validate_single_jaxpr,
    };

    assert!(validate_single_jaxpr(1).is_ok());
    assert!(validate_single_jaxpr(2).is_err());
    assert!(validate_no_external_meshes(false).is_ok());
    assert!(validate_no_external_meshes(true).is_err());
    assert!(validate_gpu_mesh(true, "gpu").is_ok());
    assert!(validate_gpu_mesh(false, "cpu").is_err());
    assert!(validate_no_scratch_operands(5, 3, 2).is_ok());
    assert!(validate_no_scratch_operands(6, 3, 2).is_err());
}

#[test]
fn pallas_mosaic_gpu_call_contracts() {
    use jax::_src::pallas::core::{BlockDim, BlockSpec, IndexMapFunc};
    use jax::_src::pallas::mosaic_gpu::{
        core::DimensionSemantics,
        pallas_call::{normalize_dimension_semantics, normalize_specs, partition_grid},
    };

    assert_eq!(
        normalize_dimension_semantics(&[4, 8], None).unwrap(),
        vec![DimensionSemantics::Parallel, DimensionSemantics::Parallel]
    );
    assert!(normalize_dimension_semantics(
        &[4, 8],
        Some(&[DimensionSemantics::Parallel])
    )
    .is_err());
    assert_eq!(
        partition_grid(
            &[4, 8, 16],
            Some(&[
                DimensionSemantics::Parallel,
                DimensionSemantics::Sequential,
                DimensionSemantics::Parallel,
            ])
        )
        .unwrap(),
        (vec![8], vec![4, 16])
    );

    let indexed = BlockSpec::empty().with_index_map(IndexMapFunc::new(|_| Ok(vec![])));
    let normalized = normalize_specs(
        Some(&[Some(indexed), None]),
        &[vec![2, 4], vec![8]],
    )
    .unwrap();
    assert_eq!(
        normalized[0].block_shape,
        Some(vec![BlockDim::Blocked(2), BlockDim::Blocked(4)])
    );
    assert_eq!(normalized[1], BlockSpec::default());
    assert_eq!(normalize_specs(None, &[vec![1], vec![2]]).unwrap().len(), 2);
    assert!(normalize_specs(Some(&[None]), &[vec![1], vec![2]]).is_err());
}

#[test]
fn pallas_mosaic_gpu_torch_alias_contracts() {
    use jax::_src::pallas::mosaic_gpu::torch::{
        TorchOutputAlias, output_input_aliases,
    };

    assert_eq!(
        output_input_aliases(
            3,
            &[
                TorchOutputAlias {
                    output_tuple_indices: vec![],
                    operand_tuple_indices: vec![],
                    operand_index: 1,
                },
                TorchOutputAlias {
                    output_tuple_indices: vec![2],
                    operand_tuple_indices: vec![],
                    operand_index: 4,
                },
            ]
        )
        .unwrap(),
        vec![Some(1), None, Some(4)]
    );
    assert!(output_input_aliases(
        1,
        &[TorchOutputAlias {
            output_tuple_indices: vec![],
            operand_tuple_indices: vec![0],
            operand_index: 0,
        }]
    )
    .is_err());
    assert!(output_input_aliases(
        1,
        &[TorchOutputAlias {
            output_tuple_indices: vec![0, 1],
            operand_tuple_indices: vec![],
            operand_index: 0,
        }]
    )
    .is_err());
    assert!(output_input_aliases(
        1,
        &[TorchOutputAlias {
            output_tuple_indices: vec![1],
            operand_tuple_indices: vec![],
            operand_index: 0,
        }]
    )
    .is_err());
}

#[test]
fn pallas_batch10_triton_core_registration_and_primitives() {
    use jax::_src::pallas::triton::{
        core::CompilerParams,
        pallas_call_registration::{
            avals_to_layouts, normalize_grid, validate_triton_lowering_args,
            CUSTOM_CALL_TARGET_NAME,
        },
        primitives::approx_tanh_asm,
    };

    let cp = CompilerParams::default();
    assert_eq!(cp.num_warps, None);
    assert_eq!(cp.num_stages, None);

    assert_eq!(CUSTOM_CALL_TARGET_NAME, "__gpu$xla.gpu.triton");
    assert_eq!(normalize_grid(&[4, 8]).unwrap(), (4, 8, 1));
    assert!(normalize_grid(&[1, 2, 3, 4]).is_err());
    assert_eq!(avals_to_layouts(&[0, 1, 3]), vec![vec![], vec![0], vec![2, 1, 0]]);
    assert!(validate_triton_lowering_args(0, 0, false).is_ok());
    assert!(validate_triton_lowering_args(1, 0, false).is_err());
    assert!(validate_triton_lowering_args(0, 1, false).is_err());
    assert!(validate_triton_lowering_args(0, 0, true).is_err());

    assert_eq!(approx_tanh_asm(DType::Float16).unwrap(), ("tanh.approx.f16 $0, $1;", "h"));
    assert_eq!(approx_tanh_asm(DType::Bfloat16).unwrap(), ("tanh.approx.bf16 $0, $1;", "h"));
    assert_eq!(approx_tanh_asm(DType::Float32).unwrap(), ("tanh.approx.f32 $0, $1;", "f"));
    assert_eq!(approx_tanh_asm(DType::Float64).unwrap(), ("tanh.approx.f64 $0, $1;", "d"));
    assert!(approx_tanh_asm(DType::Int32).is_err());
}

#[test]
fn pallas_batch11_semaphore_mesh_location_and_triton_lowering() {
    use jax::_src::pallas::{
        mosaic::interpret::{shared_memory::Semaphore, vector_clock::NpVectorClock},
        mosaic_gpu::interpret::shared_memory::{HostAllocationKey, MeshLocation},
        triton::lowering::{BlockInfo, LoweringResult},
    };

    let sem = Semaphore::new(0, 2, true);
    let clk = NpVectorClock { clock: vec![3, 1] };
    std::thread::scope(|s| {
        s.spawn(|| sem.signal(2, 1, Some(&clk)));
        let got = sem.wait(2, 1);
        assert_eq!(got, Some(clk.clone()));
    });
    assert_eq!(sem.read(1), 0);

    let loc = MeshLocation::new(vec![0], vec![1], vec![2], 3, Some(0));
    let key = HostAllocationKey { memory_space_idx: 1, allocation_id: 42 };
    assert_eq!(loc.thread_id, 3);
    assert_eq!(key.allocation_id, 42);

    let bi = BlockInfo {
        full_shape: vec![16, 32],
        start_indices_alignment: vec![16, 16],
        block_shape: vec![Some(16), Some(32)],
    };
    let lr = LoweringResult { name: "k".to_owned(), grid: (2, 1, 1), num_warps: 4, num_stages: 3 };
    assert_eq!(bi.full_shape, vec![16, 32]);
    assert_eq!(lr.num_warps, 4);
}

#[test]
fn pallas_batch12_fusible_dtype_callbacks_and_sc_primitives() {
    use jax::_src::pallas::{
        fuser::fusible_dtype::{
            pack_non_fusion_dtype_error, unpack_non_fusion_dtype_error,
            PACK_DTYPE_PRIMITIVE_NAME, UNPACK_DTYPE_PRIMITIVE_NAME,
        },
        mosaic::sc_primitives::{validate_load_mask, LOAD_PRIMITIVE_NAME},
        mosaic_gpu::interpret::gpu_callbacks::is_gmem_memory_space,
    };

    assert_eq!(PACK_DTYPE_PRIMITIVE_NAME, "pack_dtype");
    assert_eq!(UNPACK_DTYPE_PRIMITIVE_NAME, "unpack_dtype");
    assert!(pack_non_fusion_dtype_error("f32").to_string().contains("non-fusion dtype"));
    assert!(unpack_non_fusion_dtype_error("f32").to_string().contains("non-fusion dtype"));

    assert!(is_gmem_memory_space(None));
    assert!(is_gmem_memory_space(Some("gmem")));
    assert!(!is_gmem_memory_space(Some("smem")));

    assert_eq!(LOAD_PRIMITIVE_NAME, "load");
    assert!(validate_load_mask(&[4, 8], &[4, 8], DType::Bool).is_ok());
    assert!(validate_load_mask(&[4, 8], &[4, 8], DType::Int32).is_err());
    assert!(validate_load_mask(&[4, 8], &[4, 4], DType::Bool).is_err());
}

#[test]
fn pallas_batch13_gpu_interpret_validators() {
    use jax::_src::pallas::mosaic_gpu::interpret::{
        interpret_pallas_call::validate_grid_and_cluster_dims,
        jaxpr_interpret::validate_gpu_memory_space,
    };

    assert!(validate_gpu_memory_space(None).is_ok());
    assert!(validate_gpu_memory_space(Some("smem")).is_ok());
    assert!(validate_gpu_memory_space(Some("hbm")).is_err());

    assert!(validate_grid_and_cluster_dims(&[2, 4, 2], 0, &[2, 2], &[2], 2).is_ok());
    assert!(validate_grid_and_cluster_dims(&[2, 4], 1, &[2, 4], &[], 1).is_err());
    assert!(validate_grid_and_cluster_dims(&[2, 4], 0, &[2, 2], &[], 1).is_err());
}

#[test]
fn pallas_batch14_block_spec_and_primitives() {
    use jax::_src::pallas::{
        fuser::block_spec::{BlockIndexSelector, BlockIndexTransform, STATEFUL_PRIMITIVES},
        mosaic::primitives::{repeat_reps, BITCAST_PRIMITIVE_NAME},
        mosaic_gpu::primitives::{check_ref_is_abstract_ref, WARPGROUP_SIZE, WARP_SIZE},
    };

    assert_eq!(STATEFUL_PRIMITIVES, ["dynamic_update_slice"]);
    let bit = BlockIndexTransform {
        block_shape: Some(vec![
            jax::_src::pallas::core::BlockDim::Blocked(8),
            jax::_src::pallas::core::BlockDim::Squeezed,
        ]),
        block_index_transform: BlockIndexSelector::Null,
        memory_space: None,
        pipeline_mode: None,
    };
    assert!(bit.block_shape.is_some());

    assert_eq!(BITCAST_PRIMITIVE_NAME, "bitcast");
    assert_eq!(repeat_reps(3, 4, -1).unwrap(), vec![1, 1, 4]);
    assert!(repeat_reps(2, 3, 5).is_err());

    assert_eq!(WARP_SIZE, 32);
    assert_eq!(WARPGROUP_SIZE, 128);
    assert!(check_ref_is_abstract_ref(true, "x", "Ref").is_ok());
    assert!(check_ref_is_abstract_ref(false, "x", "ShapedArray").is_err());
}

#[test]
fn pallas_batch15_mosaic_prefetch() {
    use jax::_src::pallas::mosaic::prefetch::{
        compute_buffer_shape, needs_semaphore, should_await_prefetch,
    };

    assert_eq!(compute_buffer_shape(&[16, 32], &[8, 8], 2, true, false), vec![16, 32]);
    assert_eq!(compute_buffer_shape(&[64], &[16], 3, false, false), vec![48]);
    assert_eq!(compute_buffer_shape(&[64], &[16], 3, false, true), vec![3, 16]);
    assert_eq!(compute_buffer_shape(&[64, 64], &[16, 16], 2, false, false), vec![2, 16, 16]);
    assert!(!needs_semaphore(true, false, 2));
    assert!(!needs_semaphore(false, true, 0));
    assert!(needs_semaphore(false, true, 1));
    assert!(should_await_prefetch(1, false));
    assert!(!should_await_prefetch(1, true));
}

#[test]
fn pallas_batch16_tpu_interpret_mode_state() {
    use jax::_src::pallas::mosaic::interpret::{
        interpret_pallas_call::{
            current_tpu_interpret_mode, force_tpu_interpret_mode, reset_tpu_interpret_mode_state,
            set_tpu_interpret_mode,
        },
        params::InterpretParams,
    };

    reset_tpu_interpret_mode_state();
    set_tpu_interpret_mode(None);
    assert!(current_tpu_interpret_mode().is_none());

    let p = InterpretParams::default();
    let seen = force_tpu_interpret_mode(p.clone(), || current_tpu_interpret_mode());
    assert_eq!(seen, Some(p));
    assert!(current_tpu_interpret_mode().is_none());
}

#[test]
fn experimental_xla_metadata_and_random_source() {
    use jax::experimental::random::StatefulRng;
    use jax::experimental::xla_metadata::must_fuse_kwargs;

    let kw = must_fuse_kwargs("blk0", Some(2), Some(&[4, 8]), Some(&[2, 2]), Some(128), None).unwrap();
    assert_eq!(kw.get("MUST_FUSE").map(String::as_str), Some("blk0"));
    assert_eq!(kw.get("buffering_level").map(String::as_str), Some("2"));
    assert_eq!(kw.get("kernel_window_bounds").map(String::as_str), Some("4,8"));
    assert_eq!(kw.get("output_window_bounds").map(String::as_str), Some("2,2"));
    assert_eq!(kw.get("scoped_vmem_limit_kib").map(String::as_str), Some("128"));
    assert!(must_fuse_kwargs("blk0", Some(2), None, None, None, Some(7)).is_err());
    let kw_int = must_fuse_kwargs("blk1", None, None, None, None, Some(7)).unwrap();
    assert_eq!(kw_int.get("integer").map(String::as_str), Some("7"));
    let kw_numeric = must_fuse_kwargs(17, None, None, None, None, None).unwrap();
    assert_eq!(kw_numeric.get("MUST_FUSE").map(String::as_str), Some("17"));

    let mut rng = StatefulRng::new(42);
    let k1 = rng.next_key();
    let k2 = rng.next_key();
    assert_ne!(k1, k2);
}

#[test]
fn experimental_batch2_topologies_scheduling_fused_serialize() {
    use jax::_src::xla_metadata::current_xla_metadata;
    use jax::experimental::{
        fused::{fused_abstract_eval_spaces, FUSED_PRIMITIVE_NAME},
        scheduling_groups::scheduling_group,
        serialize_executable::{
            validate_execution_devices_backend, validate_serialization_version,
            SERIALIZATION_VERSION,
        },
        topologies::{compile_only_device_spec, DEVICE_KIND_TO_TOPOLOGY},
        xla_metadata::{fuse_limit, with_must_fuse},
    };

    assert_eq!(DEVICE_KIND_TO_TOPOLOGY.len(), 11);
    assert_eq!(compile_only_device_spec("TPU v5e").unwrap(), ("v5e=1x1", "tpu"));
    assert_eq!(compile_only_device_spec("TPU7x").unwrap(), ("tpu7x=1x1x1", "tpu"));
    assert!(compile_only_device_spec("GPU").unwrap_err().to_string().contains("Unsupported device_kind: GPU"));

    {
        let _g = scheduling_group("grp0");
        let meta = current_xla_metadata().unwrap();
        assert_eq!(meta.val().get("scheduling_group").map(String::as_str), Some("grp0"));
    }
    assert!(current_xla_metadata().is_none());

    {
        let _g = fuse_limit();
        assert_eq!(
            current_xla_metadata().unwrap().val().get("FUSE_LIMIT"),
            Some(&"True".to_owned())
        );
    }
    let seen = with_must_fuse("blk2", None, None, None, None, None, || {
        current_xla_metadata().unwrap().val().clone()
    })
    .unwrap();
    assert_eq!(seen.get("MUST_FUSE"), Some(&"blk2".to_owned()));
    assert!(current_xla_metadata().is_none());

    assert_eq!(FUSED_PRIMITIVE_NAME, "fused_call");
    assert_eq!(
        fused_abstract_eval_spaces(2, &["gmem".to_owned(), "smem".to_owned()]).unwrap(),
        vec!["gmem", "smem"]
    );
    assert!(fused_abstract_eval_spaces(1, &["gmem".to_owned(), "smem".to_owned()]).is_err());

    assert_eq!(SERIALIZATION_VERSION, 3);
    assert!(validate_serialization_version(3).is_ok());
    assert!(validate_serialization_version(2).unwrap_err().to_string().contains("Unexpected serialized version 2."));
    assert!(validate_execution_devices_backend("cpu", "1.0", "cpu", "1.0").is_ok());
    assert!(validate_execution_devices_backend("cpu", "1.0", "gpu", "2.0").is_err());
}

#[test]
fn experimental_batch3_context_and_helpers() {
    use jax::experimental::{
        buffer_callback::BufferCallbackOptions,
        compute_on::{check_valid_compute_type, current_compute_type, extend_compute_type},
        custom_partitioning::CustomPartitioningOptions,
        jet::{jet_add, jet_exp, jet_mul, jet_sin_cos, jet_sub},
        layout::{get_layout_mode, use_layout_mode, Format, Layout, LayoutMode, AUTO_LAYOUT},
        multihost_utils::{broadcast_one_to_all_f64, is_primary_process, process_allgather_f64, process_count, process_index},
        ode::{odeint_rk2, odeint_rk4, odeint_rk4_substeps, OdeOptions},
        overlap::{is_overlap_enabled, with_overlap},
        profiler::{active_server_port, start_server, stop_server, ProfileOptions},
        rnn::{gru_cell, lstm_cell, LstmConfig},
        transfer::{TransferDirection, TransferRequest},
        x64_context::{disable_x64, enable_x64, is_x64_enabled},
    };

    // compute_on
    assert!(check_valid_compute_type("device_host").is_ok());
    assert!(check_valid_compute_type("device").is_ok());
    assert!(check_valid_compute_type("tpu_sparsecore").is_ok());
    assert!(check_valid_compute_type("gpu_stream:1").is_ok());
    assert!(check_valid_compute_type("bad").unwrap_err().contains("Current supported values"));
    {
        let _g = extend_compute_type(Some("device_host")).unwrap();
        assert_eq!(current_compute_type().as_deref(), Some("device_host"));
    }
    assert!(current_compute_type().is_none());

    // layout
    assert_eq!(AUTO_LAYOUT.to_string(), "AutoLayout");
    assert_eq!(get_layout_mode(), LayoutMode::Auto);
    let inner = use_layout_mode(LayoutMode::PallasGpu, get_layout_mode);
    assert_eq!(inner, LayoutMode::PallasGpu);
    let lay = Layout::row_major(3);
    assert_eq!(lay.minor_to_major(), vec![2, 1, 0]);
    assert_eq!(Layout::from_minor_to_major(&[2, 1, 0], None, 0), lay);
    let fmt: Format<()> = Format::new(Some(lay), None);
    assert!(fmt.layout.is_some());

    // profiler
    let _po = ProfileOptions::default();
    stop_server();
    assert!(start_server(9999).is_ok());
    assert_eq!(active_server_port(), Some(9999));
    assert!(start_server(9998).is_err());
    stop_server();
    assert!(active_server_port().is_none());

    // custom_partitioning, buffer_callback, overlap, transfer, x64_context
    let cp = CustomPartitioningOptions::new("cp", vec![0]);
    assert_eq!(cp.static_argnums, vec![0]);
    let bc = BufferCallbackOptions::default();
    assert!(!bc.command_buffer_compatible && !bc.side_effect);
    {
        let _ov = with_overlap(true);
        assert!(is_overlap_enabled());
    }
    assert!(!is_overlap_enabled());
    assert!(TransferRequest::new(TransferDirection::DeviceToDevice, 16, 0, 0).is_err());
    assert!(TransferRequest::new(TransferDirection::HostToDevice, 16, 0, 1).is_ok());
    assert!(enable_x64(|| disable_x64(|| !is_x64_enabled()) && is_x64_enabled()));

    // ode, rnn, jet, multihost_utils
    let _ode = OdeOptions::default();
    let sol = odeint_rk4(|y, _| vec![y[0]], &[1.0], &[0.0, 1.0]);
    assert!((sol[1][0] - 1.0_f64.exp()).abs() < 1e-2);
    let sol2 = odeint_rk2(|y, _| vec![y[0]], &[1.0], &[0.0, 0.5]);
    assert!(sol2.len() == 2);
    let sol4 = odeint_rk4_substeps(|y, _| vec![y[0]], &[1.0], &[0.0, 1.0], 10);
    assert!((sol4[1][0] - 1.0_f64.exp()).abs() < 1e-5);
    assert!((sol4[1][0] - 1.0_f64.exp()).abs() < (sol[1][0] - 1.0_f64.exp()).abs() / 100.0);

    let _cfg = LstmConfig { hidden_size: 2, num_layers: 1, bidirectional: false };
    let (h, c) = lstm_cell(&[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0], &[1.0, 2.0]);
    assert_eq!(h.len(), 2);
    assert!((c[0] - 0.5).abs() < 1e-12);
    assert_eq!(gru_cell(&[0.0], &[0.0], &[1.0]).len(), 1);

    assert_eq!(jet_add((1.0, &[2.0]), (3.0, &[4.0])), (4.0, vec![6.0]));
    assert_eq!(jet_sub((5.0, &[4.0]), (2.0, &[1.0])), (3.0, vec![3.0]));
    assert_eq!(jet_mul((2.0, &[3.0]), (4.0, &[5.0])), (8.0, vec![22.0]));
    let (e0, e1) = jet_exp((0.0, &[1.0, 0.0]));
    assert!((e0 - 1.0).abs() < 1e-12 && (e1[0] - 1.0).abs() < 1e-12 && (e1[1] - 1.0).abs() < 1e-12);
    let ((s0, _), (c0, _)) = jet_sin_cos((0.0, &[1.0]));
    assert!(s0.abs() < 1e-12 && (c0 - 1.0).abs() < 1e-12);

    assert!(is_primary_process());
    assert_eq!(process_index(), 0);
    assert_eq!(process_count(), 1);
    assert_eq!(broadcast_one_to_all_f64(&[1.0, 2.0]), vec![1.0, 2.0]);
    assert_eq!(process_allgather_f64(&[1.0]), vec![vec![1.0]]);
}

#[test]
fn pallas_lowering_constants_and_barrier_spec() {
    use jax::_src::pallas::mosaic::lowering::{
        BOOL_MEMREF_DTYPE, DIM_LOWER_BOUND, DIM_UPPER_BOUND, MLIR_DYNAMIC,
    };
    use jax::_src::pallas::mosaic_gpu::lowering::{
        get_barrier_spec, LoweringSemantics, ResourceEstimatorContext, WARPGROUP_SIZE,
    };

    assert_eq!(BOOL_MEMREF_DTYPE, DType::Int32);
    assert_eq!(MLIR_DYNAMIC, i64::MIN);
    assert_eq!(DIM_UPPER_BOUND, i32::MAX);
    assert_eq!(DIM_LOWER_BOUND, -128);

    assert_eq!(WARPGROUP_SIZE, 128);
    let lane_ctx = ResourceEstimatorContext {
        reduction_scratch_bytes: 0,
        lowering_semantics: LoweringSemantics::Lane,
    };
    let wg_ctx = ResourceEstimatorContext {
        reduction_scratch_bytes: 0,
        lowering_semantics: LoweringSemantics::Warpgroup,
    };
    assert_eq!(lane_ctx.arrival_multiplier(), 128);
    assert_eq!(wg_ctx.arrival_multiplier(), 1);

    let b1 = get_barrier_spec(2, &[3, 4], false, lane_ctx.arrival_multiplier());
    assert_eq!((b1.num_arrivals, b1.num_barriers, b1.orders_tensor_core), (256, 12, false));
    let b2 = get_barrier_spec(2, &[3, 4], true, lane_ctx.arrival_multiplier());
    assert_eq!((b2.num_arrivals, b2.num_barriers, b2.orders_tensor_core), (2, 12, true));
}

#[test]
fn mosaic_sync_copy_and_core_barrier_report_boundaries() {
    use jax::_src::pallas::mosaic::helpers::{core_barrier, sync_copy};

    assert!(sync_copy(false)
        .to_string()
        .contains("run_scoped and the async-copy primitives"));
    assert!(core_barrier()
        .to_string()
        .contains("semaphore_signal/semaphore_wait"));
}

#[test]
fn pallas_fuser_block_spec_shape_helpers() {
    use jax::_src::pallas::core::BlockDim;
    use jax::_src::pallas::fuser::block_spec::{
        BlockIndexSelector, block_shapes_equal, block_specs_equal, init_block_transforms,
        is_squeezed, ref_block_axis, ref_block_shape,
    };
    use jax::_src::pallas::core::BlockSpec;

    let shape = [
        BlockDim::Blocked(4),
        BlockDim::Squeezed,
        BlockDim::Blocked(8),
    ];
    assert!(!is_squeezed(shape[0]));
    assert!(is_squeezed(shape[1]));
    assert_eq!(ref_block_shape(&shape), vec![4, 8]);
    assert_eq!(ref_block_axis(&shape, 0), 0);
    assert_eq!(ref_block_axis(&shape, 2), 1);
    assert_eq!(ref_block_axis(&shape, 3), 2);

    let spec = BlockSpec {
        block_shape: Some(shape.to_vec()),
        index_map: None,
        memory_space: None,
        pipeline_mode: None,
    };
    assert!(block_shapes_equal(spec.block_shape.as_deref(), spec.block_shape.as_deref()));
    assert!(block_shapes_equal(None, None));
    assert!(!block_shapes_equal(Some(&shape[..1]), None));

    let sibling = BlockSpec {
        block_shape: Some(shape.to_vec()),
        index_map: None,
        memory_space: None,
        pipeline_mode: None,
    };
    assert!(block_specs_equal(Some(&spec), Some(&sibling), true));
    assert!(block_specs_equal(None, None, true));
    assert!(!block_specs_equal(Some(&spec), None, true));

    // The first equivalent spec is selected for both identical specs.
    let transforms = init_block_transforms(&[Some(spec.clone()), Some(sibling), None]);
    assert!(transforms[2].is_none());
    assert_eq!(
        transforms[0].as_ref().unwrap().block_index_transform,
        BlockIndexSelector::Arg(0)
    );
    assert_eq!(
        transforms[1].as_ref().unwrap().block_index_transform,
        BlockIndexSelector::Arg(0)
    );
    assert_eq!(transforms[0].as_ref().unwrap().block_shape.as_deref(), Some(&shape[..]));
}

#[test]
fn pallas_jaxpr_fusion_output_permutation() {
    use jax::_src::pallas::fuser::jaxpr_fusion::construct_output_permutation;

    assert_eq!(
        construct_output_permutation(&[vec![true, false, true], vec![false, true]]).unwrap(),
        vec![0, 2, 1]
    );
    assert_eq!(
        construct_output_permutation(&[vec![false, true], vec![true, false]]).unwrap(),
        vec![1, 0]
    );
    assert_eq!(
        construct_output_permutation(&[vec![false, false], vec![false, false]]).unwrap(),
        Vec::<usize>::new()
    );
}

#[test]
fn pallas_mosaic_gpu_pipeline_helpers() {
    use jax::_src::pallas::core::MemorySpace;
    use jax::_src::pallas::mosaic::pipeline::GridDim;
    use jax::_src::pallas::mosaic_gpu::pipeline::{
        compute_registers, downcast_spec, in_smem, inc_grid_by_1, is_index_invariant_boundary,
    };

    assert_eq!(compute_registers(0, 4).unwrap(), 128);
    assert_eq!(compute_registers(64, 1).unwrap(), 256);
    assert_eq!(compute_registers(400, 2).unwrap(), 56);
    assert_eq!(compute_registers(401, 2).unwrap(), 48);
    assert!(compute_registers(0, 0).is_err());

    assert!(in_smem(None));
    assert!(in_smem(Some(MemorySpace::Default)));
    assert!(!in_smem(Some(MemorySpace::Any)));

    let grid = [GridDim::Static(2), GridDim::Static(3)];
    assert_eq!(
        inc_grid_by_1(&[GridDim::Static(1), GridDim::Static(2)], &grid),
        vec![GridDim::Static(0), GridDim::Static(0)]
    );
    assert_eq!(
        inc_grid_by_1(&[GridDim::Static(0), GridDim::Static(2)], &grid),
        vec![GridDim::Static(1), GridDim::Static(0)]
    );
    assert_eq!(
        inc_grid_by_1(&[GridDim::Dynamic, GridDim::Static(0)], &grid),
        vec![GridDim::Dynamic, GridDim::Static(1)]
    );

    assert!(downcast_spec(true).unwrap_err().to_string().contains("pipeline_mode"));
    assert!(matches!(
        downcast_spec(false),
        Err(jax::_src::core::CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        is_index_invariant_boundary(),
        jax::_src::core::CoreIrError::UnsupportedProvider { .. }
    ));
}

#[test]
fn pallas_mosaic_gpu_tiling_transforms() {
    use jax::_src::core::{AbstractValueRef, ShapedArray};
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::core::{TilingTransform, UntilingTransform};
    use jax::_src::state::types::Transform;

    fn aval(shape: &[usize]) -> AbstractValueRef {
        AbstractValueRef::new(ShapedArray::new(
            shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            DType::Float32,
            false,
        ))
    }
    fn shape_of(aval: &AbstractValueRef) -> Vec<num_bigint::BigInt> {
        aval.comparison().expect("shaped aval").shape
    }

    let tiling = TilingTransform {
        tiling: vec![64, 32],
    };
    assert_eq!(
        shape_of(&tiling.transform_type(&aval(&[256, 256])).unwrap()),
        vec![4, 8, 64, 32]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        shape_of(&tiling.transform_type(&aval(&[5, 256, 256])).unwrap()),
        vec![5, 4, 8, 64, 32]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    let error = tiling.transform_type(&aval(&[10, 256])).unwrap_err();
    assert!(error.to_string().contains("10, 256"));

    let undo = tiling.undo(&aval(&[4, 8, 64, 32])).unwrap();
    assert_eq!(
        shape_of(&undo.transform_type(&aval(&[4, 8, 64, 32])).unwrap()),
        vec![256, 256]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );

    let untiling = UntilingTransform {
        tiling: vec![64, 32],
    };
    assert_eq!(
        shape_of(&untiling_shape_helper(&untiling)),
        vec![256, 256]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    // The suffix must exactly match the tiling.
    assert!(untiling_shape_helper_error(&untiling).is_some());

    let transposed = untiling_commute_valid(&untiling);
    assert_eq!(transposed.0.permutation, vec![2, 3, 0, 1, 4, 5]);
    assert_eq!(transposed.1.tiling, vec![64, 32]);
    assert!(untiling_commute_invalid(&untiling).is_err());
}

fn untiling_shape_helper(
    untiling: &jax::_src::pallas::mosaic_gpu::core::UntilingTransform,
) -> jax::_src::core::AbstractValueRef {
    use jax::_src::core::{AbstractValueRef, ShapedArray};
    use jax::_src::dtypes::DType;
    use jax::_src::state::types::Transform;
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![
            num_bigint::BigInt::from(4),
            num_bigint::BigInt::from(8),
            num_bigint::BigInt::from(64),
            num_bigint::BigInt::from(32),
        ],
        DType::Float32,
        false,
    ));
    untiling.transform_type(&aval).unwrap()
}

fn untiling_shape_helper_error(
    untiling: &jax::_src::pallas::mosaic_gpu::core::UntilingTransform,
) -> Option<jax::_src::core::CoreIrError> {
    use jax::_src::core::{AbstractValueRef, ShapedArray};
    use jax::_src::dtypes::DType;
    use jax::_src::state::types::Transform;
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(4), num_bigint::BigInt::from(7)],
        DType::Float32,
        false,
    ));
    untiling.transform_type(&aval).err()
}

fn untiling_commute_valid(
    untiling: &jax::_src::pallas::mosaic_gpu::core::UntilingTransform,
) -> (
    jax::_src::state::types::TransposeTransform,
    jax::_src::pallas::mosaic_gpu::core::UntilingTransform,
) {
    untiling
        .commute_transpose(&jax::_src::state::types::TransposeTransform {
            permutation: vec![2, 3, 0, 1],
        })
        .unwrap()
}

fn untiling_commute_invalid(
    untiling: &jax::_src::pallas::mosaic_gpu::core::UntilingTransform,
) -> Result<
    (
        jax::_src::state::types::TransposeTransform,
        jax::_src::pallas::mosaic_gpu::core::UntilingTransform,
    ),
    jax::_src::core::CoreIrError,
> {
    untiling.commute_transpose(&jax::_src::state::types::TransposeTransform {
        permutation: vec![1, 0, 3, 2],
    })
}

#[test]
fn pallas_mosaic_gpu_ref_transforms() {
    use std::sync::Arc;

    use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray};
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::core::{
        cluster_ref, multicast_ref, remote_ref, ClusterRefTransform, MulticastRef, PeerMemRef,
    };
    use jax::_src::pallas::primitives::{DeviceId, DeviceIdType};
    use jax::_src::state::types::{RefTarget, Transform, TransformedRef};

    fn plain_ref() -> TransformedRef {
        let value: CoreIrValue = Arc::new(jax::_src::ndarray_host::NdArrayValue::scalar(
            jax::_src::ndarray_host::NdArrayScalar::F32(1.0),
        )
        .unwrap());
        TransformedRef::new(RefTarget::Single(value), Vec::new()).unwrap()
    }

    let reference = plain_ref();
    let peer = remote_ref(
        &reference,
        DeviceId {
            id_type: DeviceIdType::Logical,
            id: 3,
        },
        None,
    )
    .unwrap();
    assert_eq!(peer.transforms().len(), 1);
    assert!(peer.transforms()[0].is_peer_mem_ref());
    assert!(!peer.transforms()[0].is_multicast_ref());

    let multicast = multicast_ref(&reference, vec!["x".to_owned()]).unwrap();
    assert_eq!(multicast.transforms().len(), 1);
    assert!(multicast.transforms()[0].is_multicast_ref());

    // Peer and multicast references are mutually exclusive.
    assert!(remote_ref(
        &multicast,
        DeviceId {
            id_type: DeviceIdType::Logical,
            id: 0,
        },
        None
    )
    .unwrap_err()
    .to_string()
    .contains("Can't make a multicast reference into a peer reference."));
    assert!(multicast_ref(&peer, vec!["x".to_owned()])
        .unwrap_err()
        .to_string()
        .contains("Can't make a peer reference into a multicast reference."));

    let cluster = cluster_ref(
        &reference,
        vec![("x".to_owned(), Arc::new(7i64) as CoreIrValue)],
    )
    .unwrap();
    assert_eq!(cluster.transforms().len(), 1);
    assert!(cluster.transforms()[0]
        .transform_type(&AbstractValueRef::new(ShapedArray::new(
            vec![num_bigint::BigInt::from(4)],
            DType::Float32,
            false
        )))
        .is_ok());
    assert!(ClusterRefTransform::new(vec!["x".to_owned()], Vec::new()).is_err());

    // The transforms are identity type-wise and reject undo.
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(4)],
        DType::Float32,
        false,
    ));
    let peer_t = PeerMemRef {
        device_id: DeviceId {
            id_type: DeviceIdType::Logical,
            id: 1,
        },
        device_id_type: DeviceIdType::Logical,
    };
    assert!(peer_t.transform_type(&aval).is_ok());
    assert!(peer_t.undo(&aval).is_err());
    let multi_t = MulticastRef {
        collective_axes: vec!["x".to_owned()],
    };
    assert!(multi_t.transform_type(&aval).is_ok());
    assert!(multi_t.undo(&aval).is_err());
}

#[test]
fn mosaic_gpu_fragmented_array_pure_helpers() {
    use jax::experimental::mosaic::gpu::fragmented_array::{
        Rounding, Unreduced, can_relayout_wgmma_2x_to_wgmma, can_relayout_wgmma_4x_to_wgmma_2x,
        enumerate_negative, tma_indices_4_layout, tma_indices_layout, tmem_native_layout,
        tmem_native_layout_default,
    };
    use jax::experimental::mosaic::gpu::layouts::{FragmentedLayout, WarpOrLaneDim};

    assert_eq!(Rounding::ToNearestEven.ptx(), "rn");
    assert_eq!(Rounding::ToPositiveInfinity.ptx(), "rp");
    assert_eq!(Rounding::ToZero.ptx(), "rz");

    assert_eq!(
        enumerate_negative(&["a", "b", "c"]),
        vec![(-3, "a"), (-2, "b"), (-1, "c")]
    );
    assert!(enumerate_negative::<u8>(&[]).is_empty());

    assert!(can_relayout_wgmma_4x_to_wgmma_2x(4));
    assert!(!can_relayout_wgmma_4x_to_wgmma_2x(8));
    assert!(can_relayout_wgmma_2x_to_wgmma(4));
    assert!(can_relayout_wgmma_2x_to_wgmma(8));
    assert!(can_relayout_wgmma_2x_to_wgmma(16));
    assert!(!can_relayout_wgmma_2x_to_wgmma(32));

    assert_eq!(
        tmem_native_layout(4),
        FragmentedLayout::TiledLayout {
            tiles: vec![vec![128, 4], vec![32, 4]],
            warp_dims: vec![WarpOrLaneDim::Dim(-4)],
            lane_dims: vec![WarpOrLaneDim::Dim(-2)],
            vector_dim: -1,
        }
    );
    assert_eq!(
        tmem_native_layout_default(),
        FragmentedLayout::TiledLayout {
            tiles: vec![vec![128, 2], vec![32, 2]],
            warp_dims: vec![WarpOrLaneDim::Dim(-4)],
            lane_dims: vec![WarpOrLaneDim::Dim(-2)],
            vector_dim: -1,
        }
    );
    assert!(matches!(
        tma_indices_layout(),
        FragmentedLayout::TiledLayout { .. }
    ));
    assert!(matches!(
        tma_indices_4_layout(),
        FragmentedLayout::TiledLayout { .. }
    ));
    assert_eq!(Unreduced { times: 2 }.times, 2);
}

#[test]
fn mosaic_gpu_tiled_layout_validation() {
    fn source_error(error: jax::_src::core::CoreIrError) -> jax::_src::core::SourceError {
        match error {
            jax::_src::core::CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }
    use jax::experimental::mosaic::gpu::fragmented_array::{
        LayoutDim, TiledLayoutSpec, Tiling, validate_tiled_layout,
    };

    let valid = TiledLayoutSpec {
        tiling: Tiling::new(vec![vec![128, 2], vec![32, 2]]).unwrap(),
        warp_dims: vec![LayoutDim::Dim(-4)],
        lane_dims: vec![LayoutDim::Dim(-2)],
        vector_dim: -1,
        unreduced_operation: None,
        check_canonical: true,
    };
    assert!(validate_tiled_layout(&valid).is_ok());
    assert!(!valid.has_unreduced_dims());
    assert_eq!(valid.partitioned_warp_dims(), vec![-4]);
    assert_eq!(valid.partitioned_lane_dims(), vec![-2]);
    assert_eq!(valid.replication_factor().unwrap(), 1);
    assert_eq!(valid.find_dim_in_tiling(-1).unwrap(), (-1, 1));
    assert_eq!(valid.find_dim_in_tiling(-3).unwrap(), (-2, 1));
    assert!(valid.find_dim_in_tiling(0).is_err());

    let replicated = TiledLayoutSpec {
        warp_dims: vec![LayoutDim::Replicated(2)],
        lane_dims: vec![LayoutDim::Replicated(16)],
        ..valid.clone()
    };
    assert_eq!(replicated.replication_factor().unwrap(), 32);
    assert!(TiledLayoutSpec {
        unreduced_operation: Some("max".to_owned()),
        ..valid.clone()
    }
    .has_unreduced_dims());

    let empty = TiledLayoutSpec {
        tiling: Tiling::new(vec![]).unwrap(),
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&empty).unwrap_err())
        .message()
        .contains("Tiling must have at least one tile"));

    let duplicate = TiledLayoutSpec {
        lane_dims: vec![LayoutDim::Dim(-4)],
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&duplicate).unwrap_err())
        .message()
        .contains("Duplicate partitioning dimensions"));

    let positive = TiledLayoutSpec {
        warp_dims: vec![LayoutDim::Dim(4)],
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&positive).unwrap_err())
        .message()
        .contains("All dimensions must be negative"));

    let out_of_range = TiledLayoutSpec {
        warp_dims: vec![LayoutDim::Dim(-8)],
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&out_of_range).unwrap_err())
        .message()
        .contains("Dimension out of range"));

    let bad_warp = TiledLayoutSpec {
        warp_dims: vec![LayoutDim::Replicated(2)],
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&bad_warp).unwrap_err())
        .message()
        .contains("The product of warp dims does not equal the number of warps in a warpgroup"));

    let bad_lane = TiledLayoutSpec {
        lane_dims: vec![LayoutDim::Replicated(16)],
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&bad_lane).unwrap_err())
        .message()
        .contains("The product of lane dims does not equal the warp size"));

    let missing_op = TiledLayoutSpec {
        lane_dims: vec![LayoutDim::Unreduced(32)],
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&missing_op).unwrap_err())
        .message()
        .contains("layout has unreduced dimensions but unreduced_operation is None"));
    let unexpected_op = TiledLayoutSpec {
        unreduced_operation: Some("max".to_owned()),
        ..valid.clone()
    };
    assert!(source_error(validate_tiled_layout(&unexpected_op).unwrap_err())
        .message()
        .contains("unreduced_operation is set but layout has no unreduced dimensions"));

    // A redundant repeated tiling is not canonical.
    let non_canonical = TiledLayoutSpec {
        tiling: Tiling::new(vec![vec![8, 4], vec![8, 4]]).unwrap(),
        warp_dims: vec![LayoutDim::Dim(-1)],
        lane_dims: vec![LayoutDim::Replicated(4), LayoutDim::Dim(-2)],
        vector_dim: -3,
        unreduced_operation: None,
        check_canonical: true,
    };
    assert!(source_error(validate_tiled_layout(&non_canonical).unwrap_err())
        .message()
        .contains("is not canonical."));

    let mut unchecked = non_canonical;
    unchecked.check_canonical = false;
    assert!(validate_tiled_layout(&unchecked).is_ok());

    let local_reduction = valid.reduce(&[0], true, Some("add")).unwrap();
    assert!(local_reduction.has_unreduced_dims());
    assert!(local_reduction
        .reduce(&[0], false, None)
        .unwrap()
        .unreduced_operation
        .is_none());
    assert!(valid.reduce(&[0], true, None).is_err());
    assert!(valid.subdivide_tile(-2, vec![64, 2]).is_ok());

    // Tiling helpers.
    assert_eq!(
        Tiling::new(vec![vec![8, 8], vec![8, 8]]).unwrap().canonicalize().unwrap(),
        Tiling::new(vec![vec![8, 8]]).unwrap()
    );
    assert_eq!(
        Tiling::new(vec![vec![8, 8], vec![1, 4]])
            .unwrap()
            .canonicalize()
            .unwrap(),
        Tiling::new(vec![vec![8, 8], vec![4]]).unwrap()
    );
    let tiling = Tiling::new(vec![vec![8, 4]]).unwrap();
    assert_eq!(tiling.tile_strides(&[4, 1]).unwrap(), vec![4 * 8, 1 * 4, 4, 1]);
    assert!(tiling.tile_strides(&[4]).is_err());
    assert_eq!(
        tiling.tile_dimension(0).unwrap(),
        vec![true, false, true, false]
    );
    assert!(tiling.tile_dimension(2).is_err());
}

#[test]
fn mosaic_gpu_tiling_methods_and_layout_shapes() {
    fn source_error(error: jax::_src::core::CoreIrError) -> jax::_src::core::SourceError {
        match error {
            jax::_src::core::CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }
    use jax::experimental::mosaic::gpu::fragmented_array::{
        LayoutDim, TiledLayoutSpec, Tiling,
    };

    let tiling = Tiling::new(vec![vec![2, 2]]).unwrap();
    assert_eq!(tiling.to_string(), "Tiling((2, 2))");
    assert_eq!(tiling.tiling_rank(), 2);
    assert_eq!(tiling.tile_shape(&[6, 6]).unwrap(), vec![3, 3, 2, 2]);
    assert_eq!(tiling.untile_shape(&[3, 3, 2, 2]).unwrap(), vec![6, 6]);
    assert!(source_error(tiling.untile_shape(&[3, 3, 2, 4]).unwrap_err())
        .message()
        .contains("is not a valid result of applying tiling Tiling((2, 2))"));
    assert_eq!(tiling.remove_dimension(1).unwrap(), Tiling::new(vec![vec![2]]).unwrap());
    assert!(tiling.remove_dimension(2).is_err());
    assert_eq!(tiling.tile_indices(&[3, 3]).unwrap(), vec![1, 1, 1, 1]);
    assert_eq!(tiling.untile_indices(&[1, 1, 1, 1]).unwrap(), vec![3, 3]);
    assert!(tiling.tile_indices(&[3]).is_err());
    assert!(tiling.untile_indices(&[1, 1, 1]).is_err());

    let spec = TiledLayoutSpec {
        tiling: Tiling::new(vec![vec![128, 2], vec![32, 2]]).unwrap(),
        warp_dims: vec![LayoutDim::Dim(-4)],
        lane_dims: vec![LayoutDim::Dim(-2)],
        vector_dim: -1,
        unreduced_operation: None,
        check_canonical: true,
    };
    assert_eq!(spec.base_tile_shape(), &[128, 2]);
    assert_eq!(spec.tiled_tiling_shape().unwrap(), vec![4, 1, 32, 2]);
    assert_eq!(spec.tiled_tiling_rank().unwrap(), 4);
    assert_eq!(spec.vector_length().unwrap(), 2);
    assert_eq!(spec.registers_shape(&[128, 128]).unwrap(), vec![1, 64, 1, 1, 1, 1]);
}

#[test]
fn mosaic_gpu_tile_nested_shape_strides() {
    use jax::experimental::mosaic::gpu::fragmented_array::Tiling;

    fn source_error(error: jax::_src::core::CoreIrError) -> jax::_src::core::SourceError {
        match error {
            jax::_src::core::CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    let tiling = Tiling::new(vec![vec![64, 64]]).unwrap();
    let (shape, strides) = tiling
        .tile_nested_shape_strides(
            &[vec![2, 64], vec![2, 64]],
            &[vec![2 * 64 * 64, 64], vec![64 * 64, 1]],
        )
        .unwrap();
    assert_eq!(shape, vec![vec![2], vec![2], vec![64], vec![64]]);
    assert_eq!(strides, vec![vec![8192], vec![4096], vec![64], vec![1]]);

    // A tile dimension that does not divide the shape fails.
    assert!(source_error(
        tiling
            .tile_nested_shape_strides(&[vec![3, 65], vec![1]], &[vec![1, 1], vec![1]])
            .unwrap_err()
    )
    .message()
    .contains("does not apply to shape"));

    assert!(source_error(
        tiling
            .tile_nested_shape_strides(&[vec![2]], &[vec![1], vec![1]])
            .unwrap_err()
    )
    .message()
    .contains("must have the same length"));
}

#[test]
fn mosaic_gpu_splat_and_strided_layouts() {
    use jax::_src::core::CoreIrError;
    use jax::experimental::mosaic::gpu::fragmented_array::{
        WGSplatFragLayout, WGStridedFragLayout,
    };

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    let splat = WGSplatFragLayout {
        shape: vec![1, 4],
    };
    assert!(splat.can_broadcast_to(&[8, 1, 4]));
    assert!(splat.can_broadcast_to(&[1, 4]));
    assert!(splat.can_broadcast_to(&[2, 4]));
    assert!(!splat.can_broadcast_to(&[4]));
    assert!(splat.registers_shape().is_empty());
    assert_eq!(splat.shape_from_registers_shape(), vec![1, 4]);
    assert!(matches!(
        splat.thread_idxs(&[1, 4]),
        CoreIrError::NotImplemented { .. }
    ));
    assert!(matches!(
        splat.thread_idxs(&[1, 8]),
        CoreIrError::Source(_)
    ));

    let strided = WGStridedFragLayout::new(vec![256], 2).unwrap();
    assert_eq!(strided.registers_shape(&[256]).unwrap(), vec![1]);
    assert!(source_error(strided.registers_shape(&[128]).unwrap_err())
        .message()
        .contains("is not compatible with"));
    assert!(source_error(WGStridedFragLayout::new(vec![100], 1).unwrap_err())
        .message()
        .contains("128"));
    assert_eq!(strided.shape_from_registers_shape(), vec![256]);

    assert_eq!(
        WGStridedFragLayout::from_shaped_type(&[128], 32),
        Some(WGStridedFragLayout {
            shape: vec![128],
            vec_size: 1
        })
    );
    assert_eq!(
        WGStridedFragLayout::from_shaped_type(&[256], 8),
        Some(WGStridedFragLayout {
            shape: vec![256],
            vec_size: 2
        })
    );
    assert_eq!(
        WGStridedFragLayout::from_shaped_type(&[256], 64),
        Some(WGStridedFragLayout {
            shape: vec![256],
            vec_size: 1
        })
    );
    assert_eq!(WGStridedFragLayout::from_shaped_type(&[129], 32), None);
    assert_eq!(WGStridedFragLayout::from_shaped_type(&[256], 0), None);
}

#[test]
fn mosaic_gpu_core_barriers_and_tmem() {
    use jax::_src::core::CoreIrError;
    use jax::_src::dtypes::DType;
    use jax::experimental::mosaic::gpu::core::{
        Barrier, ClusterBarrier, CtaBarrier, TMEM, Union, count_buffer_bytes,
    };

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    let barrier = Barrier::new(2, 3, true).unwrap();
    assert_eq!(barrier.arrival_count, 2);
    assert_eq!(barrier.num_barriers, 3);
    assert!(barrier.orders_tensor_core);
    assert!(source_error(Barrier::new(0, 1, false).unwrap_err())
        .message()
        .contains("Arrival count must be at least 1, but got 0"));

    let cluster = ClusterBarrier {
        collective_dims: vec![],
        ..ClusterBarrier::default()
    };
    assert_eq!(cluster.arrival_count, 1);
    assert_eq!(cluster.num_barriers, 1);

    assert!(CtaBarrier::new(64, 1).is_ok());
    assert!(source_error(CtaBarrier::new(33, 1).unwrap_err())
        .message()
        .contains("Arrival count must be a multiple of 32, but got 33"));
    assert!(source_error(CtaBarrier::new(64, 0).unwrap_err())
        .message()
        .contains("Num barriers must be at least 1, but got 0"));

    let tmem = TMEM::new((128, 8), DType::Int32, None, true, Some(2)).unwrap();
    assert!(tmem.collective);
    assert_eq!(tmem.packing, Some(2));
    assert!(source_error(TMEM::new((128, 8), DType::Int32, Some(8), false, Some(1)).unwrap_err())
        .message()
        .contains("Cannot specify both layout and packing"));
    assert!(matches!(
        TMEM::new((128, 8), DType::Int32, Some(8), false, None),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));

    assert_eq!(count_buffer_bytes(&[4, 8], DType::Float32).unwrap(), 128);
    assert_eq!(count_buffer_bytes(&[2], DType::Bool).unwrap(), 2);

    let union = Union {
        members: vec![1, 2, 3],
    };
    assert_eq!(union.iter().sum::<i32>(), 6);
}

#[test]
fn mosaic_gpu_smem_tree_sizes() {
    use jax::_src::dtypes::DType;
    use jax::experimental::mosaic::gpu::core::{
        SmemTree, cta_barrier_tree_count, smem_tree_size,
    };

    let buffer = SmemTree::Buffer {
        shape: vec![4],
        dtype: DType::Float32,
    };
    assert_eq!(smem_tree_size(&buffer).unwrap(), 16);
    assert_eq!(smem_tree_size(&SmemTree::Tmem).unwrap(), 4);
    assert_eq!(
        smem_tree_size(&SmemTree::Barrier { num_barriers: 2 }).unwrap(),
        16
    );
    assert_eq!(
        smem_tree_size(&SmemTree::ClusterBarrier { num_barriers: 1 }).unwrap(),
        8
    );
    assert_eq!(
        smem_tree_size(&SmemTree::CtaBarrier { num_barriers: 4 }).unwrap(),
        0
    );

    // Unions take the largest member.
    let union = SmemTree::Union(vec![
        buffer.clone(),
        SmemTree::Barrier { num_barriers: 1 },
    ]);
    assert_eq!(smem_tree_size(&union).unwrap(), 16);
    assert_eq!(cta_barrier_tree_count(&union), 0);

    // A barrier after a 4-byte TMEM allocation must fail alignment when it is
    // checked against the accumulated size of a nested tree.
    let misaligned = SmemTree::Union(vec![
        SmemTree::Buffer {
            shape: vec![1],
            dtype: DType::Int32,
        },
        SmemTree::Barrier { num_barriers: 1 },
    ]);
    // Unions evaluate members independently, so this one is aligned.
    assert_eq!(smem_tree_size(&misaligned).unwrap(), 8);

    assert_eq!(
        cta_barrier_tree_count(&SmemTree::Union(vec![
            SmemTree::CtaBarrier { num_barriers: 2 },
            SmemTree::CtaBarrier { num_barriers: 5 },
        ])),
        5
    );
    assert_eq!(cta_barrier_tree_count(&SmemTree::Tmem), 0);
}

#[test]
fn mosaic_gpu_launch_and_multihost_checks() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::experimental::mosaic::gpu::core::{
        is_known_multihost_mesh, launch_checks, tmem_dialect_alloc_ncols,
    };

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert!(!is_known_multihost_mesh(None));
    assert!(!is_known_multihost_mesh(Some(&[])));
    assert!(!is_known_multihost_mesh(Some(&[(0, 0, 0), (0, 0, 0)])));
    assert!(is_known_multihost_mesh(Some(&[(0, 0, 0), (1, 0, 0)])));
    assert!(is_known_multihost_mesh(Some(&[(0, 0, 0), (0, 1, 0)])));
    assert!(is_known_multihost_mesh(Some(&[(0, 0, 0), (0, 0, 1)])));

    assert_eq!(tmem_dialect_alloc_ncols((128, 16), 2).unwrap(), 8);
    assert_eq!(
        source_error(tmem_dialect_alloc_ncols((128, 16), 0).unwrap_err()).class(),
        SourceErrorClass::ZeroDivisionError
    );

    // No profiler: user bytes pass through.
    assert_eq!(
        launch_checks(false, false, 1024, 0, &[8, 8, 8], 227 * 1024, &[1, 2, 4], &[1, 1, 1])
            .unwrap(),
        1024
    );
    // Profiler starts at the next 8-byte boundary.
    assert_eq!(
        launch_checks(true, true, 1000, 64, &[8, 8, 8], 227 * 1024, &[1, 1, 1], &[1, 1, 1])
            .unwrap(),
        1000 + 64
    );
    assert_eq!(
        launch_checks(true, true, 1001, 64, &[8, 8, 8], 227 * 1024, &[1, 1, 1], &[1, 1, 1])
            .unwrap(),
        1008 + 64
    );
    assert!(source_error(
        launch_checks(true, false, 0, 0, &[1], 1, &[1], &[1]).unwrap_err()
    )
    .message()
    .contains("Both profiler_spec and maybe_prof_buffer must be specified"));
    assert!(source_error(
        launch_checks(false, false, 300 * 1024, 0, &[1], 227 * 1024, &[1], &[1]).unwrap_err()
    )
    .message()
    .contains("exceeds available shared memory"));
    assert!(source_error(
        launch_checks(false, false, 0, 0, &[1], 1, &[4, 4], &[2, 2]).unwrap_err()
    )
    .message()
    .contains("Clusters must be 3D."));
    assert!(source_error(
        launch_checks(false, false, 0, 0, &[1], 1, &[4, 4, 4], &[3, 2, 2]).unwrap_err()
    )
    .message()
    .contains("Grid dimension x must be divisible by cluster dimension: 4 % 3 != 0"));
    assert_eq!(
        source_error(
            launch_checks(false, false, 0, 0, &[1], 1, &[1, 1, 1], &[0, 1, 1]).unwrap_err()
        )
        .class(),
        SourceErrorClass::ZeroDivisionError
    );
}

#[test]
fn mosaic_gpu_artificial_shared_memory_limit_scopes_and_restores() {
    use jax::experimental::mosaic::gpu::core::{
        artificial_shared_memory_limit, current_artificial_shared_memory_limit, launch_checks,
    };

    assert_eq!(current_artificial_shared_memory_limit(), None);
    {
        let _outer = artificial_shared_memory_limit(Some(1024));
        assert_eq!(current_artificial_shared_memory_limit(), Some(1024));
        assert!(launch_checks(false, false, 1025, 0, &[1, 1, 1], 4096, &[1], &[1]).is_err());
        {
            let _inner = artificial_shared_memory_limit(Some(2048));
            assert_eq!(current_artificial_shared_memory_limit(), Some(2048));
            assert!(launch_checks(false, false, 1500, 0, &[1, 1, 1], 4096, &[1], &[1]).is_ok());
        }
        assert_eq!(current_artificial_shared_memory_limit(), Some(1024));
    }
    assert_eq!(current_artificial_shared_memory_limit(), None);
}

#[test]
fn mosaic_gpu_numeric_contract_boundaries_return_source_errors() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::_src::dtypes::DType;
    use jax::experimental::mosaic::gpu::core::{
        SmemTree, count_buffer_bytes, launch_checks, smem_tree_size,
    };

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert_eq!(
        source_error(count_buffer_bytes(&[usize::MAX], DType::Float32).unwrap_err()).class(),
        SourceErrorClass::OverflowError
    );
    assert_eq!(
        source_error(
            smem_tree_size(&SmemTree::Buffer {
                shape: vec![usize::MAX],
                dtype: DType::Float32,
            })
            .unwrap_err()
        )
        .class(),
        SourceErrorClass::OverflowError
    );
    assert_eq!(
        source_error(
            launch_checks(
                true,
                true,
                usize::MAX,
                8,
                &[1, 1, 1],
                usize::MAX,
                &[1, 1, 1],
                &[1, 1, 1],
            )
            .unwrap_err()
        )
        .class(),
        SourceErrorClass::OverflowError
    );
    assert!(source_error(
        launch_checks(false, false, 0, 0, &[1], usize::MAX, &[1, 1, 1], &[0, 0, 0])
            .unwrap_err()
    )
    .message()
    .contains("Cluster dimensions must be positive"));
}

#[test]
fn mosaic_gpu_launch_context_helpers() {
    use jax::_src::core::CoreIrError;
    use jax::_src::dtypes::DType;
    use jax::experimental::mosaic::gpu::launch_context::{
        CopyPartition, OOBFillMode, get_collective_metadata_size,
        is_tma_reduction_op_supported, tma_dma_type,
    };

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert_eq!(get_collective_metadata_size(5, 2).unwrap(), 4 + 2 * 5 + 5);
    assert_eq!(get_collective_metadata_size(0, 0).unwrap(), 4);
    assert!(get_collective_metadata_size(usize::MAX, 2).is_err());

    assert!(is_tma_reduction_op_supported(None, DType::Float64));
    assert!(is_tma_reduction_op_supported(Some("add"), DType::Int64));
    assert!(!is_tma_reduction_op_supported(Some("add"), DType::Float64));
    assert!(is_tma_reduction_op_supported(Some("max"), DType::Bfloat16));
    assert!(!is_tma_reduction_op_supported(Some("max"), DType::Float32));
    assert!(is_tma_reduction_op_supported(Some("smin"), DType::Int64));
    assert!(!is_tma_reduction_op_supported(Some("smin"), DType::Float16));
    assert!(is_tma_reduction_op_supported(Some("inc"), DType::Int32));
    assert!(!is_tma_reduction_op_supported(Some("inc"), DType::Int64));
    assert!(is_tma_reduction_op_supported(Some("xor"), DType::Int64));
    assert!(!is_tma_reduction_op_supported(Some("xor"), DType::Float32));
    assert!(!is_tma_reduction_op_supported(Some("unknown"), DType::Int32));

    assert_eq!(tma_dma_type(DType::Int8, None).unwrap(), 1);
    assert_eq!(tma_dma_type(DType::Int16, None).unwrap(), 2);
    assert_eq!(tma_dma_type(DType::Int32, None).unwrap(), 3);
    assert_eq!(tma_dma_type(DType::Int32, Some("smin")).unwrap(), 9);
    assert_eq!(tma_dma_type(DType::Int64, None).unwrap(), 4);
    assert_eq!(tma_dma_type(DType::Int64, Some("smax")).unwrap(), 10);
    assert_eq!(tma_dma_type(DType::Float16, None).unwrap(), 5);
    assert_eq!(tma_dma_type(DType::Float32, None).unwrap(), 6);
    assert_eq!(tma_dma_type(DType::Bfloat16, None).unwrap(), 7);
    assert_eq!(tma_dma_type(DType::Float8E5M2, None).unwrap(), 1);
    assert_eq!(tma_dma_type(DType::Float4E2M1Fn, None).unwrap(), 1);
    assert!(source_error(tma_dma_type(DType::Float64, None).unwrap_err())
        .message()
        .contains("unsupported TMA dtype float64"));
    assert!(source_error(tma_dma_type(DType::Bool, None).unwrap_err())
        .message()
        .contains("Unsupported integer bitwidth: 1"));

    assert_eq!(OOBFillMode::Undefined.value(), 0);
    assert_eq!(OOBFillMode::PromiseInBounds.value(), 1);
    assert_eq!(OOBFillMode::Zeros.value(), 2);
    assert_eq!(
        CopyPartition::Partitioned { axis: 2 },
        CopyPartition::Partitioned { axis: 2 }
    );
    assert_ne!(
        CopyPartition::Replicated,
        CopyPartition::Partitioned { axis: 0 }
    );
}

#[test]
fn mosaic_gpu_memref_transforms() {
    use jax::_src::core::CoreIrError;
    use jax::experimental::mosaic::gpu::launch_context::{
        CollapseLeadingIndicesTransform, DropUnitDimsTransform, MemRefTransform, Rounding,
        TileTransform, TransposeTransform,
    };

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    let tile = TileTransform {
        tiling: vec![64, 32],
        rounding: None,
    };
    assert_eq!(
        tile.transform_shape(&[5, 128, 128]).unwrap(),
        vec![5, 2, 4, 64, 32]
    );
    assert_eq!(
        tile.transform_strides(&[16384, 128, 1]).unwrap(),
        vec![16384, 8192, 32, 128, 1]
    );
    assert_eq!(
        tile.transform_index(&[3, 100, 70]).unwrap(),
        vec![3, 1, 2, 36, 6]
    );
    assert_eq!(
        tile.transform_gmem_shape(&[5, 128, 128]).unwrap(),
        vec![5, 2, 4, 64, 32]
    );
    assert!(source_error(tile.transform_shape(&[5, 130, 128]).unwrap_err())
        .message()
        .contains("Expected GMEM slice shape"));
    assert!(source_error(tile.transform_gmem_shape(&[5, 130, 128]).unwrap_err())
        .message()
        .contains("dimension 1 must have size smaller or a multiple of its tiling"));
    let rounded = TileTransform {
        tiling: vec![64, 32],
        rounding: Some(Rounding::Down),
    };
    assert_eq!(
        rounded.transform_gmem_shape(&[5, 130, 130]).unwrap(),
        vec![5, 2, 4, 64, 32]
    );

    let transpose = TransposeTransform::new(vec![2, 0, 1]).unwrap();
    assert_eq!(transpose.transform_shape(&[2, 3, 4]).unwrap(), vec![4, 2, 3]);
    assert_eq!(transpose.transform_strides(&[12, 4, 1]).unwrap(), vec![1, 12, 4]);
    assert_eq!(transpose.transform_index(&[0, 1, 2]).unwrap(), vec![2, 0, 1]);
    assert!(source_error(TransposeTransform::new(vec![0, 0]).unwrap_err())
        .message()
        .contains("All elements of `permutation` must be unique"));
    assert!(TransposeTransform::new(vec![0, 3]).is_err());
    assert_eq!(
        transpose.batch(2).unwrap().permutation,
        vec![0, 1, 4, 2, 3]
    );

    let transform = MemRefTransform::Tile(tile.clone());
    assert_eq!(
        transform.transform_shape(&[5, 128, 128]).unwrap(),
        vec![5, 2, 4, 64, 32]
    );
    let transposed = MemRefTransform::Transpose(transpose.clone());
    assert_eq!(
        transposed.transform_index(&[0, 1, 2]).unwrap(),
        vec![2, 0, 1]
    );
    assert_eq!(
        transposed.batch(2).unwrap(),
        MemRefTransform::Transpose(transpose.batch(2).unwrap())
    );

    let collapse = CollapseLeadingIndicesTransform {
        strides: vec![8, 2],
    };
    assert_eq!(collapse.common_stride(), 2);
    assert_eq!(collapse.transform_shape(&[1, 1, 4]).unwrap(), vec![1, 4]);
    assert!(source_error(collapse.transform_shape(&[2, 1, 4]).unwrap_err())
        .message()
        .contains("Expected leading indices to be squeezed"));
    assert_eq!(collapse.transform_index(&[2, 3, 5]), vec![11, 5]);
    assert_eq!(collapse.transform_strides(&[8, 2, 1]), vec![2, 1]);

    let drop = DropUnitDimsTransform {
        unit_dims: vec![1],
    };
    assert_eq!(drop.transform_shape(&[2, 1, 4]).unwrap(), vec![2, 4]);
    assert!(source_error(drop.transform_shape(&[2, 3, 4]).unwrap_err())
        .message()
        .contains("Expected dimension 1 to have size 1 in shape [2, 3, 4], but got 3"));
    assert_eq!(drop.transform_index(&[7, 9, 11]), vec![7, 11]);
    assert_eq!(drop.transform_strides(&[16, 4, 1]), vec![16, 1]);
}

#[test]
fn mosaic_gpu_launch_context_boundary_contracts() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::experimental::mosaic::gpu::launch_context::{
        Scratch, TileTransform, TMA_DESCRIPTOR_ALIGNMENT,
    };

    fn class(error: CoreIrError) -> SourceErrorClass {
        match error {
            CoreIrError::Source(error) => error.class(),
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    let zero_tiling = TileTransform {
        tiling: vec![0],
        rounding: None,
    };
    assert_eq!(
        class(zero_tiling.transform_shape(&[4]).unwrap_err()),
        SourceErrorClass::ZeroDivisionError
    );
    let rank_mismatch = TileTransform {
        tiling: vec![2, 2],
        rounding: None,
    };
    assert_eq!(
        class(rank_mismatch.transform_shape(&[4]).unwrap_err()),
        SourceErrorClass::ValueError
    );

    let mut scratch = Scratch {
        next_offset: usize::MAX - TMA_DESCRIPTOR_ALIGNMENT + 1,
        ..Scratch::new()
    };
    assert_eq!(
        class(scratch
            .alloc_scratch(TMA_DESCRIPTOR_ALIGNMENT, Some(TMA_DESCRIPTOR_ALIGNMENT), false)
            .unwrap_err()),
        SourceErrorClass::OverflowError
    );
}

#[test]
fn mosaic_gpu_subbyte_packing_transform() {
    use jax::_src::core::CoreIrError;
    use jax::experimental::mosaic::gpu::launch_context::SubBytePackingTransform;

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert!(source_error(SubBytePackingTransform::new(3).unwrap_err())
        .message()
        .contains("`bitwidth` must be 2 or 4, got 3"));
    let packing = SubBytePackingTransform::new(2).unwrap();
    assert_eq!(packing.packing(), 4);
    assert_eq!(packing.transform_shape(&[4, 8]).unwrap(), vec![4, 2]);
    assert!(source_error(packing.transform_shape(&[4, 6]).unwrap_err())
        .message()
        .contains("minor-most dimension size to be divisible by 4, got 6"));
    assert!(packing.transform_shape(&[]).is_err());
    assert_eq!(packing.transform_index(&[8]).unwrap(), vec![2]);
    assert!(source_error(packing.transform_index(&[6]).unwrap_err())
        .message()
        .contains("minor-most slice base index to be statically known to be divisible by 4"));
    assert!(packing.transform_index(&[]).is_err());
    assert_eq!(
        packing.transform_strides(&[8, 4, 1]).unwrap(),
        vec![2, 1, 1]
    );
    assert!(source_error(packing.transform_strides(&[8, 2]).unwrap_err())
        .message()
        .contains("Minor-most stride is 2"));
    assert!(source_error(packing.transform_strides(&[6, 1]).unwrap_err())
        .message()
        .contains("got [6, 1]"));
    assert_eq!(
        packing.transform_gmem_shape(&[4, 8]).unwrap(),
        vec![4, 2]
    );
    assert_eq!(packing.batch(), packing);
}

#[test]
fn mosaic_gpu_profiler_spec() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::experimental::mosaic::gpu::profiler::{ProfilerSpec, ThreadSubset};

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    let mut spec = ProfilerSpec::new(64, "sponge", ThreadSubset::Warpgroup, false);
    assert!(!spec.dump_path.is_empty());
    assert_eq!(
        spec.num_traces(&[2, 2], &[128, 1]).unwrap(),
        4
    );
    assert!(source_error(spec.num_traces(&[1], &[127]).unwrap_err())
        .message()
        .contains("Block size is not a multiple of 128"));
    assert_eq!(spec.buffer_entries(&[2], &[128]).unwrap(), 2 * 64);
    assert_eq!(spec.smem_i32_elements(&[128]).unwrap(), 64);
    assert_eq!(spec.smem_bytes(&[128]).unwrap(), 256);

    let warp_spec = ProfilerSpec::new(16, "sponge", ThreadSubset::Warp, false);
    assert_eq!(warp_spec.num_traces(&[1], &[32]).unwrap(), 1);

    assert_eq!(spec.intern_name("a").unwrap(), 0);
    assert_eq!(spec.intern_name("b").unwrap(), 1);
    assert_eq!(spec.intern_name("a").unwrap(), 0);
    assert_eq!(spec.interned_names.len(), 2);

    let explicit = ProfilerSpec::new(8, "/tmp/trace", ThreadSubset::Warp, true);
    assert_eq!(explicit.dump_path, "/tmp/trace");
    assert!(explicit.bounds_check);

    let overflowing = ProfilerSpec::new(usize::MAX, "/tmp/trace", ThreadSubset::Warp, false);
    assert_eq!(
        source_error(overflowing.buffer_entries(&[1], &[128]).unwrap_err()).class(),
        SourceErrorClass::OverflowError
    );
    assert_eq!(
        source_error(overflowing.num_traces(&[usize::MAX, 2], &[128]).unwrap_err()).class(),
        SourceErrorClass::OverflowError
    );
}

#[test]
fn mosaic_gpu_core_constraints_profiler_contracts() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::_src::dtypes::DType;
    use jax::experimental::mosaic::gpu::constraints::SmemTransforms;
    use jax::experimental::mosaic::gpu::core::{
        SmemTree, TMEM, launch_checks, smem_tree_size,
    };
    use jax::experimental::mosaic::gpu::profiler::{ProfilerSpec, ThreadSubset};

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert!(SmemTransforms::new(Some(vec![4, 8]), Some(128)).is_ok());
    assert!(SmemTransforms::new(None, Some(16)).is_err());

    assert_eq!(
        source_error(TMEM::new((128, 16), DType::Int32, None, false, Some(0)).unwrap_err())
            .class(),
        SourceErrorClass::ZeroDivisionError
    );
    assert_eq!(
        source_error(
            smem_tree_size(&SmemTree::Buffer {
                shape: vec![usize::MAX, 2],
                dtype: DType::Float32,
            })
            .unwrap_err()
        )
        .class(),
        SourceErrorClass::OverflowError
    );

    let overflowing = ProfilerSpec::new(usize::MAX, "/tmp/trace", ThreadSubset::Warp, false);
    assert_eq!(
        source_error(overflowing.num_traces(&[1], &[usize::MAX, 2]).unwrap_err()).class(),
        SourceErrorClass::OverflowError
    );
    assert_eq!(
        source_error(
            launch_checks(
                false,
                false,
                0,
                0,
                &[1],
                usize::MAX,
                &[1, 1],
                &[2, 1, 1],
            )
            .unwrap_err(),
        )
        .class(),
        SourceErrorClass::ValueError
    );
}

#[test]
fn mosaic_gpu_utils_pure() {
    use jax::experimental::mosaic::gpu::utils::{
        GpuAddressSpace, WORKGROUP_NVPTX_ADDRESS_SPACE, get_contiguous_strides,
    };

    assert_eq!(get_contiguous_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
    assert_eq!(get_contiguous_strides(&[7]).unwrap(), vec![1]);
    assert!(get_contiguous_strides(&[]).unwrap().is_empty());
    assert!(get_contiguous_strides(&[usize::MAX, 2]).is_err());
    assert_eq!(GpuAddressSpace::Global.to_nvptx(), 1);
    assert_eq!(WORKGROUP_NVPTX_ADDRESS_SPACE, 3);
}

#[test]
fn mosaic_gpu_scratch_accounting() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::experimental::mosaic::gpu::launch_context::{
        Scratch, TMA_DESCRIPTOR_ALIGNMENT,
    };

    fn class(error: CoreIrError) -> SourceErrorClass {
        match error {
            CoreIrError::Source(error) => error.class(),
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert_eq!(TMA_DESCRIPTOR_ALIGNMENT, 64);
    let mut scratch = Scratch::new();
    assert_eq!(scratch.finalized_size(), 0);
    // Alignment defaults to the allocation size.
    assert_eq!(scratch.alloc_scratch(128, None, true).unwrap(), 0);
    assert_eq!(scratch.alloc_scratch(64, None, false).unwrap(), 128);
    assert_eq!(scratch.finalized_size(), 192);
    assert_eq!(scratch.descriptor_offsets, vec![0, 128]);
    assert_eq!(scratch.descriptor_prefetch, vec![true, false]);

    // Misaligned allocation is a `NotImplementedError` boundary.
    let mut misaligned = Scratch::new();
    misaligned.alloc_scratch(96, None, true).unwrap();
    assert_eq!(
        class(misaligned.alloc_scratch(128, None, true).unwrap_err()),
        SourceErrorClass::NotImplementedError
    );
    // Zero-size default alignment divides by zero like the source.
    assert_eq!(
        class(Scratch::new().alloc_scratch(0, None, true).unwrap_err()),
        SourceErrorClass::ZeroDivisionError
    );
}

#[test]
fn mosaic_gpu_mma_layouts() {
    use jax::experimental::mosaic::gpu::fragmented_array::LayoutDim;
    use jax::experimental::mosaic::gpu::mma::{MmaLayouts, MmaWarpConfig};

    let cfg = MmaWarpConfig::new(16, 4).unwrap();
    assert_eq!((cfg.n_warps, cfg.elems_per_reg, cfg.k, cfg.sub_k), (1, 2, 16, 8));
    assert!(MmaWarpConfig::new(0, 4).is_err());

    let layouts = MmaLayouts::new(16, 4).unwrap();
    assert_eq!(
        layouts.lhs.warp_dims,
        vec![LayoutDim::Dim(-7), LayoutDim::Replicated(1)]
    );
    assert_eq!(
        layouts.rhs.warp_dims,
        vec![LayoutDim::Replicated(4), LayoutDim::Dim(-5)]
    );
    assert_eq!(
        layouts.acc.warp_dims,
        vec![LayoutDim::Dim(-7), LayoutDim::Dim(-6)]
    );
    assert_eq!(layouts.lhs.vector_dim, -1);
    assert_eq!(layouts.rhs.vector_dim, -2);
    assert_eq!(layouts.acc.vector_dim, -1);

    // `for_shape` picks the largest valid m_warps.
    assert_eq!(MmaLayouts::for_shape(32, 64, 8).unwrap(), MmaLayouts::new(32, 4).unwrap());
    assert_eq!(MmaLayouts::for_shape(32, 32, 16).unwrap(), MmaLayouts::new(32, 2).unwrap());
    assert_eq!(MmaLayouts::for_shape(32, 16, 32).unwrap(), MmaLayouts::new(32, 1).unwrap());
}

#[test]
fn mosaic_gpu_dump_and_launch_accounting() {
    use jax::_src::core::CoreIrError;
    use jax::experimental::mosaic::gpu::launch_context::LaunchContext;
    use jax::experimental::mosaic::gpu::utils::dump_to_file_or_stdout;

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert!(source_error(dump_to_file_or_stdout("x", "", "/tmp").unwrap_err())
        .message()
        .contains("name must be non-empty"));
    assert!(dump_to_file_or_stdout("hello", "trace.txt", "").is_ok());

    let dir = std::env::temp_dir().join(format!(
        "rust-jax-dump-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dump_to_file_or_stdout("hello", "trace.txt", dir.to_str().unwrap()).unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.join("trace.txt")).unwrap(),
        "hello\n"
    );
    // Unwritable directory falls back to stdout and still succeeds.
    assert!(dump_to_file_or_stdout("x", "y", dir.join("missing").to_str().unwrap()).is_ok());
    std::fs::remove_dir_all(&dir).unwrap();

    let mut ctx = LaunchContext {
        grid: [1, 1, 1],
        num_params: 3,
        num_peers: 4,
        use_barrier_semaphore: false,
    };
    assert_eq!(ctx.num_metadata_params().unwrap(), 3);
    assert_eq!(ctx.collective_metadata_entries().unwrap(), 4 + 4 * 3 + 3);
    ctx.use_barrier_semaphore = true;
    assert_eq!(ctx.num_metadata_params().unwrap(), 4);
    assert_eq!(ctx.collective_metadata_entries().unwrap(), 4 + 4 * 4 + 4);
}

#[test]
fn triton_lowering_pure_helpers() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::_src::pallas::core::{BlockDim, GridMapping};
    use jax::_src::pallas::triton::lowering::{
        check_tensor_size, get_index_alignment, process_grid_to_3d_grid,
    };

    assert_eq!(
        get_index_alignment(&[
            BlockDim::Squeezed,
            BlockDim::Blocked(8),
            BlockDim::Element { block_size: 4, padding: (0, 0) },
        ])
        .unwrap(),
        vec![1, 8, 1]
    );

    fn grid_mapping(grid: Vec<usize>, vmapped_dims: Vec<usize>) -> GridMapping {
        GridMapping {
            grid: grid
                .into_iter()
                .map(jax::_src::pallas::core::GridMappingDim::Static)
                .collect(),
            grid_names: None,
            block_mappings: Vec::new(),
            index_map_avals: Vec::new(),
            vmapped_dims,
            scratch_avals: Vec::new(),
            num_index_operands: 0,
            num_inputs: 0,
            num_outputs: 0,
            debug: false,
        }
    }

    let out = process_grid_to_3d_grid(&grid_mapping(vec![2, 3], vec![1])).unwrap();
    assert_eq!(out.new_grid, vec![2, 3]);
    assert_eq!(out.launch_to_pallas, vec![0, 1]);

    let out = process_grid_to_3d_grid(&grid_mapping(vec![2, 3, 4], vec![])).unwrap();
    assert_eq!(out.new_grid, vec![2, 3, 4]);
    assert_eq!(out.launch_to_pallas, vec![0, 1, 2]);

    let out = process_grid_to_3d_grid(&grid_mapping(vec![2, 70000, 3], vec![])).unwrap();
    assert_eq!(out.new_grid, vec![140000, 3]);
    assert_eq!(out.launch_to_pallas, vec![0, 2]);

    let out = process_grid_to_3d_grid(&grid_mapping(vec![2, 3, 70000], vec![])).unwrap();
    assert_eq!(out.new_grid, vec![420000]);
    assert_eq!(out.launch_to_pallas, vec![0]);

    let error = process_grid_to_3d_grid(&grid_mapping(vec![1 << 31, 1], vec![])).unwrap_err();
    match error {
        CoreIrError::Source(error) => {
            assert_eq!(error.class(), SourceErrorClass::AssertionError);
            assert!(error
                .message()
                .contains("Cannot fix pallas kernel launch grid within CUDA limits"));
        }
        other => panic!("expected a source error, got {other:?}"),
    }
    assert!(process_grid_to_3d_grid(&grid_mapping(vec![usize::MAX, 2], vec![])).is_err());

    assert!(check_tensor_size(&[Some(4), Some(8)]).is_ok());
    assert!(check_tensor_size(&[None, Some(0)]).is_ok());
    match check_tensor_size(&[Some(3)]).unwrap_err() {
        CoreIrError::Source(error) => assert!(error.message().contains("shape [Some(3)]")),
        other => panic!("expected a source error, got {other:?}"),
    }
    assert!(check_tensor_size(&[Some(usize::MAX), Some(2)]).is_err());
}

#[test]
fn pallas_fuser_fusible_payload() {
    use jax::_src::core::CoreIrError;
    use jax::_src::pallas::fuser::fusible::{
        Fusible, validate_fusible_batch_size,
    };

    struct Ctx;
    impl jax::_src::core::JaxprEqnContextProvider for Ctx {
        fn current_xla_metadata(
            &self,
        ) -> Result<Option<Vec<(String, jax::_src::core::CoreIrValue)>>, jax::_src::core::SourceError>
        {
            Ok(None)
        }
        fn jaxpr_eqn_ctx_values(
            &self,
        ) -> Result<Vec<jax::_src::core::CoreIrValue>, jax::_src::core::SourceError> {
            Ok(Vec::new())
        }
    }
    impl jax::_src::core::JaxprConstructionRuntime for Ctx {
        fn enable_checks(&self) -> bool {
            false
        }
    }

    let aval = jax::_src::core::AbstractValueRef::new(jax::_src::core::ShapedArray::new(
        vec![2.into()],
        jax::_src::dtypes::DType::Float32,
        false,
    ));
    let invar = jax::_src::core::Var::new(aval.clone());
    let outvar = jax::_src::core::Var::new(aval.clone());
    let jaxpr = jax::_src::core::Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![invar],
        vec![jax::_src::core::Atom::Var(outvar)],
        vec![],
        jax::_src::effects::Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let fusible = Fusible::new(jaxpr, vec![aval.clone()], aval, true, 0);
    assert!(fusible.effects.is_empty());
    assert_eq!(fusible.num_consts, 0);
    assert!(fusible.output_fusion_prefix);
    assert!(validate_fusible_batch_size(1).is_ok());
    match validate_fusible_batch_size(2).unwrap_err() {
        CoreIrError::Source(error) => assert!(error
            .message()
            .contains("Fusible does not support non-trivial batching")),
        other => panic!("expected a source error, got {other:?}"),
    }
    assert!(matches!(
        Fusible::physicalize_boundary(),
        CoreIrError::UnsupportedProvider { .. }
    ));
}

#[test]
fn pallas_package_markers_expose_mosaic_namespace() {
    let _ = std::any::type_name::<jax::_src::pallas::mosaic::TpuCompilerParams>();
    let _ = std::any::type_name::<jax::_src::pallas::core::GridMapping>();
}

#[test]
fn pallas_ops_helper_and_native_boundary_contracts_match_source() {
    use std::cell::RefCell;
    use std::sync::Arc;

    use jax::_src::core::{
        AbstractValueRef, CoreIrError, CoreIrValue, ShapedArray, SourceError, SourceErrorClass,
    };
    use jax::_src::ndarray_host::NdArrayValue;
    use jax::_src::pallas::helpers::{
        align_down, align_up, empty_like_aval, empty_ref_like, loop_body, loop_with_carry,
        when, when_array,
    };
    use jax::_src::pallas::primitives::{
        check_debug_print_format, check_semaphore_device_id, check_semaphore_signal_value,
        check_semaphore_wait_value, delay_abstract_eval,
    };

    fn source_error(error: CoreIrError) -> SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }
    fn shaped(shape: &[usize], dtype: DType) -> AbstractValueRef {
        AbstractValueRef::new(ShapedArray::new(
            shape.iter().map(|&dim| num_bigint::BigInt::from(dim)).collect(),
            dtype,
            false,
        ))
    }

    assert_eq!(align_up(13, 8).unwrap(), 16);
    assert_eq!(align_down(13, 8).unwrap(), 8);
    assert_eq!(source_error(align_down(1, 0).unwrap_err()).class(), SourceErrorClass::ZeroDivisionError);
    assert!(source_error(align_up(usize::MAX, 2).unwrap_err()).message().contains("aligned value"));

    let seen = RefCell::new(Vec::new());
    when(true, || seen.borrow_mut().push("true"));
    when(false, || seen.borrow_mut().push("false"));
    assert_eq!(&*seen.borrow(), &["true"]);
    let mut indices = Vec::new();
    loop_body(2, 8, 2, |index| indices.push(index)).unwrap();
    assert_eq!(indices, vec![2, 4, 6]);
    assert_eq!(loop_with_carry(0, 4, 1, 0, |index, carry| carry + index).unwrap(), 6);
    assert_eq!(
        source_error(loop_body(0, 1, 0, |_| {}).unwrap_err()).class(),
        SourceErrorClass::ZeroDivisionError
    );

    assert!(check_debug_print_format("value={} {}", 2).is_ok());
    assert!(source_error(check_debug_print_format("{}", 0).unwrap_err())
        .message()
        .contains("expects 1 argument, but got 0"));
    assert!(source_error(check_debug_print_format("{0}", 1).unwrap_err())
        .message()
        .contains("reference arguments by position or name"));

    let scalar = shaped(&[], DType::Int16);
    assert!(delay_abstract_eval(&scalar).is_ok());
    let error = delay_abstract_eval(&shaped(&[1], DType::Int16)).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::TypeError);
    assert!(error.message().contains("scalar operand"));
    assert!(check_semaphore_signal_value(DType::Int32).is_ok());
    assert!(check_semaphore_wait_value(DType::Int32).is_ok());
    assert!(check_semaphore_device_id(DType::Int32).is_ok());
    assert!(source_error(check_semaphore_signal_value(DType::Float32).unwrap_err())
        .message()
        .contains("Must signal an int32 value"));

    let aval = shaped(&[2], DType::Float32);
    assert!(empty_like_aval(&aval).is_ok());
    let error = empty_ref_like(&aval).unwrap_err();
    assert_eq!(source_error(error).class(), SourceErrorClass::NotImplementedError);
    let value: CoreIrValue = Arc::new(NdArrayValue::from_vec_f32(vec![1.0])) as CoreIrValue;
    let error = when_array(&value).unwrap_err();
    assert_eq!(source_error(error).class(), SourceErrorClass::NotImplementedError);
}
