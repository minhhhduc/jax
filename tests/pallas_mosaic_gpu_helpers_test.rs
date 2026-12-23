//! Port checks for the pure `jax/_src/pallas/mosaic_gpu/helpers.py` helpers.

use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic_gpu::helpers::{
    find_swizzle, format_tcgen05_sparse_metadata, inline_ptx, planar_snake, warp_map,
};

fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn sparse_metadata_formatting_validates_and_reshapes() {
    // 16-bit operands: K = 2 * 32 = 64.
    assert_eq!(
        format_tcgen05_sparse_metadata(DType::Uint2, &[128, 32, 2], DType::Float16).unwrap(),
        vec![1, 1, 128, 64]
    );
    assert_eq!(
        format_tcgen05_sparse_metadata(DType::Uint2, &[256, 32, 2], DType::Float8E4M3).unwrap(),
        vec![2, 1, 128, 64]
    );

    assert!(source_error(
        format_tcgen05_sparse_metadata(DType::Uint8, &[128, 32, 2], DType::Float16).unwrap_err()
    )
    .message()
    .contains("Expected metadata dtype to be uint2"));
    assert!(source_error(
        format_tcgen05_sparse_metadata(DType::Uint2, &[128, 32], DType::Float16).unwrap_err()
    )
    .message()
    .contains("Expected metadata to be 3-dimensional"));
    assert!(source_error(
        format_tcgen05_sparse_metadata(DType::Uint2, &[128, 32, 3], DType::Float16).unwrap_err()
    )
    .message()
    .contains("trailing dimension of the metadata to be 2"));
    assert!(source_error(
        format_tcgen05_sparse_metadata(DType::Uint2, &[64, 32, 2], DType::Float16).unwrap_err()
    )
    .message()
    .contains("cannot reshape the sparse metadata"));
    let error = format_tcgen05_sparse_metadata(DType::Uint2, &[128, 32, 2], DType::Float32)
        .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Sparse metadata format not implemented"));
}

#[test]
fn swizzle_uses_the_largest_divisor() {
    assert_eq!(find_swizzle(128 * 8, "").unwrap(), 128);
    assert_eq!(find_swizzle(64 * 8, "").unwrap(), 64);
    assert_eq!(find_swizzle(32 * 8, "").unwrap(), 32);
    assert_eq!(find_swizzle(16 * 8, "").unwrap(), 16);
    assert_eq!(find_swizzle(256 * 8, "").unwrap(), 128);

    let error = find_swizzle(1000, "lhs").unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("No valid out swizzle for lhs: minor dimension has 1000 bits"));
    assert!(source_error(find_swizzle(1000, "").unwrap_err())
        .message()
        .contains("No valid out swizzle: minor dimension has 1000 bits"));
}

#[test]
fn planar_snake_matches_the_documented_order() {
    // (8, 8), minor_dim=0, tile_width=2: the first values of the table.
    assert_eq!(planar_snake(0, (8, 8), 0, 2).unwrap(), (0, 0));
    assert_eq!(planar_snake(1, (8, 8), 0, 2).unwrap(), (1, 0));
    assert_eq!(planar_snake(2, (8, 8), 0, 2).unwrap(), (0, 1));
    assert_eq!(planar_snake(16, (8, 8), 0, 2).unwrap(), (2, 7));
    assert_eq!(planar_snake(30, (8, 8), 0, 2).unwrap(), (2, 0));
    assert_eq!(planar_snake(31, (8, 8), 0, 2).unwrap(), (3, 0));
    assert_eq!(planar_snake(63, (8, 8), 0, 2).unwrap(), (7, 0));

    // minor_dim=1 returns the pair in (major, minor) order.
    let (minor, major) = planar_snake(16, (8, 8), 0, 2).unwrap();
    assert_eq!(planar_snake(16, (8, 8), 1, 2).unwrap(), (major, minor));

    // A partial trailing tile uses the last tile width.
    // shape (5, 4), minor=0, tile_width=2 -> 2 full tiles of 2 minors, last
    // partial tile of width 1.
    let (m, major) = planar_snake(2 * 2 * 4, (5, 4), 0, 2).unwrap();
    assert_eq!((m, major), (4, 0));

    assert!(source_error(planar_snake(0, (8, 8), 0, 0).unwrap_err())
        .message()
        .contains("tile_width must be positive"));
}

#[test]
fn gpu_lowering_helpers_report_their_boundaries() {
    assert!(source_error(inline_ptx("nop;"))
        .message()
        .contains("inline_mgpu lowering hook"));
    assert!(source_error(warp_map())
        .message()
        .contains("WarpMesh and mpmd layers"));
}
