use jax::experimental::checkify::{
    CheckifyError, Error, ErrorCategory, all_checks, check, check_error, checkify, debug_check,
};
use jax::experimental::compute_on::{ComputeOnOptions, check_valid_compute_type, compute_on};
use jax::experimental::random::stateful_rng;
use jax::experimental::shard_map::{ShardMapOptions, shard_map};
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

#[test]
fn experimental_frontend_contract_batch() {
    let compute_options = ComputeOnOptions::new("device", ["device"])
        .unwrap()
        .with_compiler_options("{}");
    let compute_wrapped = compute_on(|value: i32| value + 1, compute_options.clone());
    assert_eq!(compute_wrapped.apply(4), 5);
    assert_eq!(compute_wrapped.options(), &compute_options);

    let shard_options = ShardMapOptions::new(true, ["x"]).unwrap();
    let shard_wrapped = shard_map(|value: i32| value * 2, shard_options.clone());
    assert_eq!(shard_wrapped.apply(3), 6);
    assert_eq!(shard_wrapped.options(), &shard_options);
    assert!(ShardMapOptions::new(true, [""]).is_err());

    let mut rng = stateful_rng(7);
    assert_ne!(rng.next_key(), rng.next_key());
}

#[test]
fn experimental_checkify_frontend_contract() {
    assert_eq!(all_checks.len(), 4);
    assert!(check(true, "ok").is_ok());
    assert!(debug_check(false, "boom").unwrap_err().to_string().contains("check"));

    let (error, value) = checkify(|| 11_u32)();
    assert_eq!(value, 11);
    assert!(check_error(&error).is_ok());
    assert_eq!(Error::ok(), error);
}
