use jax::_src::dtypes::DType;
use jax::experimental::pallas::ops::tpu::megablox::{common, gmm, ops};

#[test]
fn megablox_common_contract_matches_source() {
    assert!(common::is_tpu("TPU v5p"));
    assert_eq!(common::tpu_kind("TPU v5p"), "TPU v5p");
    assert_eq!(common::tpu_generation("TPU7x").unwrap(), 7);
    assert!(common::supports_bfloat16_matmul_for_device("TPU v4"));
    assert!(!common::supports_bfloat16_matmul_for_device("TPU v3"));
    assert!(common::assert_is_supported_dtype(DType::Bfloat16).is_ok());
    assert!(common::assert_is_supported_dtype(DType::Float64).is_err());
    assert_eq!(
        common::select_input_dtype(DType::Bfloat16, DType::Bfloat16, true),
        DType::Bfloat16
    );
}

#[test]
fn megablox_gmm_and_tgmm_frontend_contracts() {
    let gmm = gmm::validate_gmm_contract(
        &[256, 64],
        DType::Bfloat16,
        &[2, 64, 128],
        DType::Bfloat16,
        DType::Int32,
        DType::Float32,
        Some((128, 128, 128)),
        &[],
        0,
        None,
        false,
        "TPU v5p",
    )
    .unwrap();
    assert_eq!((gmm.m, gmm.k, gmm.n, gmm.num_groups), (256, 64, 128, 2));
    assert_eq!(gmm.input_dtype, DType::Bfloat16);

    let tgmm = gmm::validate_tgmm_contract(
        &[64, 256],
        DType::Float32,
        &[256, 128],
        DType::Float32,
        2,
        DType::Int32,
        DType::Float32,
        Some((128, 128, 128)),
        &[],
        0,
        Some(2),
        Some(DType::Float32),
        "CPU",
    )
    .unwrap();
    assert_eq!((tgmm.m, tgmm.k, tgmm.n), (256, 64, 128));
    assert_eq!(tgmm.num_current_groups, 2);

    assert!(gmm::validate_args(
        1,
        DType::Float32,
        3,
        DType::Float32,
        DType::Int32,
        3,
        "CPU"
    )
    .unwrap_err()
    .to_string()
    .contains("Expected 2-tensor for 'lhs'"));
    assert!(gmm::normalize_group_offset(&[1], 0)
        .unwrap_err()
        .to_string()
        .contains("group_offset must be a ()-shaped array"));
    assert!(gmm::resolve_tiling(None, 1, 2, 3)
        .unwrap_err()
        .to_string()
        .contains("No tuned tiling found"));
}

#[test]
fn megablox_metadata_masks_and_vjp_residual() {
    let (metadata, num_tiles) =
        gmm::make_group_metadata(&[128, 64, 64], 256, 128, 0, 3, false).unwrap();
    assert_eq!(num_tiles, 3);
    assert_eq!(gmm::group_size(&metadata, 1).unwrap(), 64);
    assert_eq!(gmm::store_mask(&metadata, 1, 128, 2).unwrap().len(), 128);
    assert_eq!(
        gmm::zero_uninitialized_mask(&metadata.group_offsets, 1, 1, 256)
            .unwrap()
            .iter()
            .filter(|valid| **valid)
            .count(),
        64
    );

    let residual = ops::make_gmm_vjp_residual(2, 3);
    assert_eq!(residual.num_actual_groups, 3);
    assert!(ops::rhs_gradient_is_transposed(true));
    assert_eq!(ops::DEFAULT_TILING, (128, 128, 128));
}
