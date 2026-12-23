//! Tests for expanded `jax/experimental/mosaic/*` layout (22/22 files).

use jax::experimental::mosaic::gpu::launch_context::{MemRefTransform, TileTransform};
use jax::experimental::mosaic::gpu::layouts::{
    FragmentedLayout, LayoutAttr, LayoutKind, Replicated, SwizzlingMode, TransformAttr,
    TransformValue, WarpOrLaneDim, from_layout_attr, from_transform_attr, pprint_layout,
    splat_is_compatible_with_tiled, to_layout_attr, to_layout_attr_string, to_transform_attr,
};

#[test]
fn mosaic_gpu_submodules_and_constants() {
    assert_eq!(jax::experimental::mosaic::gpu::wgmma::MIN_SM_ARCH, "sm_90a");
    assert_eq!(jax::experimental::mosaic::gpu::tcgen05::MIN_SM_ARCH, "sm_100a");
    assert_eq!(jax::experimental::mosaic::gpu::mma::MMA_WARPGROUP_SIZE, 128);
    assert_eq!(
        jax::experimental::mosaic::gpu::examples::flash_attention::EXAMPLE_NAME,
        "flash_attention"
    );
    assert_eq!(jax::experimental::mosaic::gpu::utils::align_up(10, 8).unwrap(), 16);
}

#[test]
fn mosaic_gpu_src_package_reexports_compiler_params() {
    assert_eq!(
        jax::_src::pallas::mosaic_gpu::MosaicGpuCompilerParams::default().num_stages,
        0
    );
}

#[test]
fn extend_src_package_keeps_random_facade() {
    assert_ne!(
        jax::_src::extend::random::threefry2x32::threefry_2x32([1, 2], &[0, 0]),
        [0, 0]
    );
}

#[test]
fn mosaic_layout_descriptors_round_trip_without_native_mlir() {
    let layouts = [
        FragmentedLayout::WGSplatFragLayout {
            shape: vec![128, 64],
        },
        FragmentedLayout::WGStridedFragLayout {
            shape: vec![128, 64],
            vec_size: 4,
        },
        FragmentedLayout::TiledLayout {
            tiles: vec![vec![8, 16]],
            warp_dims: vec![WarpOrLaneDim::Dim(-2)],
            lane_dims: vec![WarpOrLaneDim::Replicated(Replicated { times: 2 })],
            vector_dim: -1,
        },
    ];
    for layout in layouts {
        let attr = to_layout_attr(&layout).unwrap();
        assert_eq!(from_layout_attr(&attr), layout);
    }
    assert!(to_layout_attr(&FragmentedLayout::Named(LayoutKind::Wgmma)).is_err());
    assert!(matches!(
        to_layout_attr(&FragmentedLayout::WGSplatFragLayout { shape: vec![8] }).unwrap(),
        LayoutAttr::WGSplat { .. }
    ));
}

#[test]
fn mosaic_transform_and_splat_contracts_match_python_boundary() {
    for raw in [0, 32, 64, 128] {
        assert_eq!(SwizzlingMode::try_from(raw).unwrap().value(), raw);
    }
    assert!(SwizzlingMode::try_from(16).is_err());

    let tile = MemRefTransform::Tile(TileTransform {
        tiling: vec![8, 4],
        rounding: None,
    });
    let attr = to_transform_attr(&tile).unwrap();
    assert_eq!(attr, TransformAttr::Tile { tiling: vec![8, 4] });
    assert_eq!(
        from_transform_attr(&attr).unwrap(),
        TransformValue::MemRef(tile)
    );

    let splat = FragmentedLayout::WGSplatFragLayout {
        shape: vec![128, 128],
    };
    let tiled = FragmentedLayout::TiledLayout {
        tiles: vec![vec![8, 16]],
        warp_dims: vec![],
        lane_dims: vec![],
        vector_dim: -1,
    };
    assert!(splat_is_compatible_with_tiled(&splat, &tiled));
    let incompatible = FragmentedLayout::TiledLayout {
        tiles: vec![vec![7, 16]],
        warp_dims: vec![],
        lane_dims: vec![],
        vector_dim: -1,
    };
    assert!(!splat_is_compatible_with_tiled(&splat, &incompatible));
    assert_eq!(
        pprint_layout(&FragmentedLayout::Named(LayoutKind::Wgmma)),
        "WGMMA"
    );
    assert!(to_layout_attr_string(&splat).contains("WGSplatFragLayout"));
}
