//! Port of core cases from `jax/tests/custom_partitioning_sharding_rule_test.py`.
use jax::_src::custom_partitioning_sharding_rule::{check_factor, SdyShardingRule};

#[test]
fn sdy_sharding_rule_validation() {
    assert!(check_factor("batch_0").is_ok());
    assert!(check_factor("").is_err());
    assert!(check_factor("9abc").is_err());
    assert!(check_factor("a-b").is_err());
    assert!(SdyShardingRule::new(vec![vec!["m".into(), "k".into()]], vec![vec!["m".into()]]).is_ok());
    assert!(SdyShardingRule::new(vec![vec!["1x".into()]], vec![]).is_err());
}
