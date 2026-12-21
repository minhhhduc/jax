//! Source-verified tests for `mosaic/pipeline.py` and `mosaic/gpu/layouts.py`.

use jax::_src::pallas::mosaic::pipeline::{
    create_blocked_slice, create_bounded_slice, DynamicSlice,
};
use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::experimental::mosaic::gpu::layouts::{
    from_layout_attr, from_transform_attr, pprint_layout, splat_is_compatible_with_tiled,
    to_layout_attr, to_layout_attr_string, to_swizzle_transform_attr, to_transform_attr,
    FragmentedLayout, LayoutAttr, LayoutKind, SwizzlingMode, TransformAttr, TransformValue,
    WarpOrLaneDim,
};
use jax::experimental::mosaic::gpu::dialect_lowering::{
    memref_transforms_from_transforms_attr, swizzle_from_transforms_attr, tile_offset,
    tile_strides,
};
use jax::experimental::mosaic::gpu::launch_context::{MemRefTransform, TileTransform};

#[test]
fn pipeline_blocked_and_bounded_slices() {
    assert_eq!(
        create_blocked_slice(1, 16, 64, None).unwrap(),
        DynamicSlice { start: 16, size: 16 }
    );
    assert!(create_blocked_slice(0, 16, 50, None).is_err());
    assert!(create_blocked_slice(0, 15, 50, Some(8)).is_err());
    assert_eq!(
        create_blocked_slice(3, 16, 50, Some(8)).unwrap(),
        DynamicSlice { start: 48, size: 8 }
    );
    assert_eq!(
        create_blocked_slice(0, 16, 50, Some(8)).unwrap(),
        DynamicSlice { start: 0, size: 16 }
    );

    assert_eq!(
        create_bounded_slice(40, 16, 16, 50, Some(8)).unwrap(),
        DynamicSlice { start: 40, size: 16 }
    );
    assert_eq!(
        create_bounded_slice(45, 16, 16, 50, Some(8)).unwrap(),
        DynamicSlice { start: 45, size: 8 }
    );

    let zero_block = create_blocked_slice(0, 0, 1, None).unwrap_err();
    assert!(matches!(
        zero_block,
        CoreIrError::Source(error) if error.class() == SourceErrorClass::ZeroDivisionError
    ));
    let zero_tiling = create_bounded_slice(0, 1, 1, 1, Some(0)).unwrap_err();
    assert!(matches!(
        zero_tiling,
        CoreIrError::Source(error) if error.class() == SourceErrorClass::ZeroDivisionError
    ));
    let start_overflow = create_blocked_slice(2, i64::MAX, 1, None).unwrap_err();
    assert!(matches!(
        start_overflow,
        CoreIrError::Source(error) if error.class() == SourceErrorClass::OverflowError
    ));
    let end_overflow = create_bounded_slice(i64::MAX, 1, 1, i64::MAX, Some(1)).unwrap_err();
    assert!(matches!(
        end_overflow,
        CoreIrError::Source(error) if error.class() == SourceErrorClass::OverflowError
    ));
}

#[test]
fn mosaic_gpu_layouts_pprint_and_attr() {
    assert_eq!(
        pprint_layout(&FragmentedLayout::Named(LayoutKind::Wgmma)),
        "WGMMA"
    );
    assert_eq!(
        pprint_layout(&FragmentedLayout::Named(LayoutKind::TmemNative)),
        "TCGEN05_TMEM_NATIVE"
    );
    let splat = FragmentedLayout::WGSplatFragLayout { shape: vec![128, 64] };
    assert!(to_layout_attr_string(&splat).contains("WGSplatFragLayout"));
    let attr = to_layout_attr(&splat).unwrap();
    assert_eq!(from_layout_attr(&attr), splat);
    assert_eq!(
        attr,
        LayoutAttr::WGSplat {
            shape: vec![128, 64]
        }
    );
    let tiled = FragmentedLayout::TiledLayout {
        tiles: vec![vec![64, 8]],
        warp_dims: vec![WarpOrLaneDim::Dim(-1)],
        lane_dims: vec![WarpOrLaneDim::Dim(-2)],
        vector_dim: -1,
    };
    assert!(splat_is_compatible_with_tiled(&splat, &tiled));
    assert!(!splat_is_compatible_with_tiled(
        &FragmentedLayout::WGSplatFragLayout {
            shape: vec![63, 64]
        },
        &tiled
    ));
}

#[test]
fn mosaic_gpu_transform_attrs_roundtrip_frontend_contract() {
    let transform = MemRefTransform::Tile(TileTransform {
        tiling: vec![8, 16],
        rounding: None,
    });
    let tile_attr = to_transform_attr(&transform).unwrap();
    assert_eq!(
        tile_attr,
        TransformAttr::Tile {
            tiling: vec![8, 16]
        }
    );
    assert_eq!(
        from_transform_attr(&tile_attr).unwrap(),
        TransformValue::MemRef(transform)
    );

    let swizzle_attr = to_swizzle_transform_attr(SwizzlingMode::Byte128);
    assert_eq!(SwizzlingMode::try_from(128).unwrap(), SwizzlingMode::Byte128);
    assert_eq!(SwizzlingMode::Byte128.value(), 128);
    assert_eq!(
        from_transform_attr(&swizzle_attr).unwrap(),
        TransformValue::Swizzle(SwizzlingMode::Byte128)
    );

    let unsupported = MemRefTransform::Transpose(
        jax::experimental::mosaic::gpu::launch_context::TransposeTransform::new(vec![0])
            .unwrap(),
    );
    assert!(matches!(
        to_transform_attr(&unsupported),
        Err(CoreIrError::NotImplemented { .. })
    ));
}

#[test]
fn mosaic_gpu_dialect_transform_helpers_match_source_contracts() {
    let attrs = vec![
        TransformAttr::Tile { tiling: vec![8, 4] },
        TransformAttr::Swizzle {
            mode: SwizzlingMode::Byte128,
        },
    ];
    assert_eq!(
        swizzle_from_transforms_attr(&attrs).unwrap(),
        SwizzlingMode::Byte128
    );
    assert_eq!(memref_transforms_from_transforms_attr(&attrs).len(), 1);
    assert!(swizzle_from_transforms_attr(&[
        TransformAttr::Swizzle {
            mode: SwizzlingMode::Byte32,
        },
        TransformAttr::Swizzle {
            mode: SwizzlingMode::Byte64,
        },
    ])
    .is_err());

    assert_eq!(tile_offset(&[0, 32, 64], &[16, 32]).unwrap(), vec![0, 2, 2, 0, 0]);
    assert!(tile_offset(&[1, 32], &[16, 32]).is_err());
    assert_eq!(
        tile_strides(&[2048, 32, 1], &[8, 4]).unwrap(),
        vec![2048, 256, 32, 4, 1]
    );
    assert!(tile_strides(&[32, 2048, 1], &[8, 4]).is_err());
}
