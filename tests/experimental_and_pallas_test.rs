use jax::experimental::checkify::{CheckifyError, ErrorCategory};
use jax::experimental::compute_on::check_valid_compute_type;
use jax::experimental::shard_map::ShardMapOptions;
use jax::pallas::fuser::FuserOptions;
use jax::pallas::mosaic_gpu::MosaicGpuCompilerParams;
use jax::pallas::tpu::TpuCompilerParams;
use jax::pallas::tpu_sc::TpuScCompilerParams;

#[test]
fn experimental_and_pallas_facades_work() {
    let e = CheckifyError::fail(2, ErrorCategory::Index, "oob");
    assert!(e.throw().is_err());
    assert!(check_valid_compute_type("device").is_ok());
    assert!(ShardMapOptions::default().check_rep);

    assert!(!FuserOptions::default().enable_fusion);
    assert_eq!(MosaicGpuCompilerParams::default().num_stages, 0);
    assert_eq!(TpuCompilerParams::default().vmem_limit_bytes, None);
    assert_eq!(TpuScCompilerParams::default().num_subcores, 0);
}
