//! Port of `jax/tests/mosaic_test.py`.

use jax::experimental::mosaic::MosaicConfig;

#[test]
fn mosaic_config_for_arch_sets_target() {
    let cfg = MosaicConfig::for_arch("sm_90a");
    assert_eq!(cfg.target_arch.as_deref(), Some("sm_90a"));
    assert!(!cfg.enable_pipeline_emit);
}
