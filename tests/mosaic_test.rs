//! Port of `jax/tests/mosaic_test.py`.

use jax::experimental::mosaic::MosaicConfig;
use jax::experimental::mosaic::gpu::Tiling;

#[test]
fn mosaic_config_for_arch_sets_target() {
    let cfg = MosaicConfig::for_arch("sm_90a");
    assert_eq!(cfg.target_arch.as_deref(), Some("sm_90a"));
    assert!(!cfg.enable_pipeline_emit);
}

#[test]
fn mosaic_tiling_validates_and_expands_trailing_dimensions() {
    let tiling = Tiling::new(vec![vec![2, 4]]).unwrap();
    assert_eq!(tiling.tile_shape(&[8, 12]).unwrap(), vec![4, 3, 2, 4]);
    assert!(tiling.tile_shape(&[8, 11]).is_err());
    assert!(Tiling::new(vec![vec![2], vec![2, 4]]).is_err());
    assert!(Tiling::new(vec![vec![0, 4]]).is_err());
}
