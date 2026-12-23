use jax::_src::custom_partitioning_sharding_rule::{check_factor, SdyShardingRule};
use jax::_src::ffi::{lookup_ffi_target, register_ffi_target, FfiCallOptions};
use jax::_src::hijax::HiPrimitiveSpec;
use jax::_src::hypothesis_test_util::PropertyTestConfig;
use jax::_src::pmap::PmapOptions;
use jax::_src::shard_map::ShardMapOptions;
use jax::_src::test_multiprocess::MultiprocessTestConfig;
use jax::_src::tpu_custom_call::TpuCustomCallOptions;

#[test]
fn remaining_root_helpers_behave_as_expected() {
    assert!(check_factor("batch_dim_0").is_ok());
    assert!(check_factor("1bad").is_err());
    assert!(check_factor("bad-char").is_err());
    assert!(SdyShardingRule::new(vec![vec!["m".into(), "k".into()]], vec![vec!["m".into()]]).is_ok());

    let opts = FfiCallOptions::new("my_op");
    assert_eq!(opts.target_name, "my_op");
    register_ffi_target("my_op", "cpu");
    assert_eq!(lookup_ffi_target("my_op").as_deref(), Some("cpu"));

    assert_eq!(HiPrimitiveSpec::new("hi", true).name, "hi");
    assert_eq!(PropertyTestConfig::default().max_examples, 30);
    assert_eq!(PmapOptions::default().in_axes, Some(0));
    assert!(ShardMapOptions::default().check_rep);
    assert_eq!(MultiprocessTestConfig::single_process().num_processes, 1);
    assert!(!TpuCustomCallOptions::default().has_side_effects);
}
