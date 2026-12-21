//! Tests for deepened `experimental::{roofline, multihost_utils, fused, mosaic}`.

use jax::experimental::fused::FusedOptions;
use jax::experimental::mosaic::MosaicConfig;
use jax::experimental::multihost_utils::{broadcast_one_to_all_f64, process_allgather_f64};
use jax::experimental::roofline::RooflineResult;

#[test]
fn roofline_bound_and_time_estimate() {
    let r = RooflineResult {
        flops: 1000,
        unshared_hbm_bytes: 500,
        ..Default::default()
    };
    assert!((r.arithmetic_intensity() - 2.0).abs() < 1e-12);
    assert!(r.is_memory_bound(1000.0, 100.0)); // ridge = 10 > 2
    assert!(!r.is_memory_bound(100.0, 100.0)); // ridge = 1 < 2
    assert!((r.estimated_time_secs(1000.0, 100.0) - 5.0).abs() < 1e-12);
}

#[test]
fn multihost_fused_and_mosaic_helpers() {
    assert_eq!(broadcast_one_to_all_f64(&[1.0, 2.0]), vec![1.0, 2.0]);
    assert_eq!(process_allgather_f64(&[3.0])[0], vec![3.0]);

    let opts = FusedOptions::new(vec!["hbm".to_owned()]).with_space("vmem");
    assert_eq!(opts.output_count(), 2);
    assert!(opts.validate().is_ok());

    let cfg = MosaicConfig::for_arch("sm_90a").with_pipeline_emit(true);
    assert!(cfg.enable_pipeline_emit);
    assert!(cfg.is_hopper_or_newer());
    assert!(!MosaicConfig::for_arch("sm_80").is_hopper_or_newer());
}
