//! Port checks for `jax/_src/tpu_info.py` hardware info and tiling.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::tpu_info::{
    ChipVersion, Tiling, chip_version_from_device_kind, get_tpu_info_for_chip, infer_tiling,
    tpu_info_impl,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn chip_tables_match_the_source() {
    let v5p = tpu_info_impl(ChipVersion::TpuV5p, 1).unwrap();
    assert_eq!(v5p.generation, 5);
    assert_eq!(v5p.hbm_capacity_bytes, 103_000_000_000 / 2);
    assert_eq!(v5p.bf16_ops_per_second, 459_000_000_000_000 / 2);
    assert!(v5p.is_split_chip());
    assert!(!v5p.is_megacore());
    let sparse = v5p.sparse_core.expect("v5p has a sparse core");
    assert_eq!((sparse.num_cores, sparse.num_subcores, sparse.num_lanes), (4, 16, 8));

    let v4_mega = tpu_info_impl(ChipVersion::TpuV4, 2).unwrap();
    assert!(!v4_mega.is_split_chip());
    assert!(v4_mega.is_megacore());
    assert_eq!(v4_mega.cmem_capacity_bytes, 134_000_000 / 2);

    let v2 = tpu_info_impl(ChipVersion::TpuV2, 2).unwrap();
    assert_eq!(v2.hbm_capacity_bytes, 16_000_000_000 / 2);
    assert_eq!(v2.int8_ops_per_second, 0);
    assert!(v2.sparse_core.is_none());

    let v8t = tpu_info_impl(ChipVersion::Tpu8t, 1).unwrap();
    assert_eq!(v8t.num_sublanes, 16);
    assert_eq!(
        v8t.sparse_core.expect("v8t sparse core").vmem_capacity_bytes,
        256 * 1024
    );
}

#[test]
fn chip_kind_aliases_and_logical_core_validation_match_source() {
    for (kind, version) in [
        ("TPU v2", ChipVersion::TpuV2),
        ("TPU v3", ChipVersion::TpuV3),
        ("TPU v4 lite", ChipVersion::TpuV4i),
        ("TPU v4", ChipVersion::TpuV4),
        ("TPU v5 lite", ChipVersion::TpuV5e),
        ("TPU v5", ChipVersion::TpuV5p),
        ("TPU v6 lite", ChipVersion::TpuV6e),
        ("TPU7", ChipVersion::Tpu7),
        ("TPU7x", ChipVersion::Tpu7x),
        ("TPU8i", ChipVersion::Tpu8i),
        ("TPU8t", ChipVersion::Tpu8t),
    ] {
        assert_eq!(chip_version_from_device_kind(kind), Some(version));
    }
    assert_eq!(chip_version_from_device_kind("CPU"), None);
    assert_eq!(
        get_tpu_info_for_chip(ChipVersion::TpuV5p, 2).unwrap().num_cores,
        2
    );
    let error = get_tpu_info_for_chip(ChipVersion::TpuV3, 2).unwrap_err();
    assert!(source_error(error).message().contains("must have num_tensor_cores_per_logical_device=1"));
}

#[test]
fn matmul_support_and_sublane_tiling() {
    let v3 = tpu_info_impl(ChipVersion::TpuV3, 2).unwrap();
    assert!(v3.is_matmul_supported(DType::Float32, DType::Float32));
    assert!(!v3.is_matmul_supported(DType::Bfloat16, DType::Float32));

    let v5e = tpu_info_impl(ChipVersion::TpuV5e, 1).unwrap();
    assert!(v5e.is_matmul_supported(DType::Int8, DType::Uint8));
    assert!(v5e.is_matmul_supported(DType::Int4, DType::Uint4));
    assert!(!v5e.is_matmul_supported(DType::Int8, DType::Float32));

    assert_eq!(v5e.get_sublane_tiling(DType::Float32).unwrap(), 8);
    assert_eq!(v5e.get_sublane_tiling(DType::Int8).unwrap(), 32);

    let v5p = tpu_info_impl(ChipVersion::TpuV5p, 2).unwrap();
    assert!(v5p.is_matmul_supported(DType::Int4, DType::Int4));
    assert!(!v5p.is_matmul_supported(DType::Int4, DType::Float32));
}

#[test]
fn tiling_shapes_and_inferred_layouts() {
    assert_eq!(Tiling::Compact.shape(None), vec![8, 128]);
    assert_eq!(Tiling::SparseCore.shape(None), vec![8]);

    let v6e = tpu_info_impl(ChipVersion::TpuV6e, 1).unwrap();
    assert_eq!(Tiling::Compact.shape(Some(&v6e)), vec![8, 128]);
    // v6e's sparse core has 8 lanes.
    assert_eq!(Tiling::SparseCore.shape(Some(&v6e)), vec![8]);

    // Compact 2D tiling fills the last two dims; leading dims get 1.
    assert_eq!(
        infer_tiling(&[2, 3, 128, 128], Some(DType::Float32), None, 5).unwrap(),
        vec![Some(1), Some(1), Some(8), Some(128)]
    );
    // 1D compact tiling uses the lane count.
    assert_eq!(
        infer_tiling(&[16], Some(DType::Float32), None, 5).unwrap(),
        vec![Some(128)]
    );
    // int4 packs eight elements per 32-bit unit.
    assert_eq!(
        infer_tiling(&[8], Some(DType::Int4), Some(Tiling::SparseCore), 5).unwrap(),
        vec![Some(64)]
    );
    // Types without a dtype have unknown tiling.
    assert_eq!(
        infer_tiling(&[4, 8], None, None, 5).unwrap(),
        vec![None, None]
    );
    assert!(source_error(infer_tiling(&[], Some(DType::Float32), None, 5).unwrap_err())
        .message()
        .contains("Shape must have at least 2 dimensions: shape=[]"));
}
