//! Port of core cases from `jax/tests/fused_test.py`.
use jax::experimental::fused::FusedOptions;

#[test]
fn fused_options_validation() {
    assert!(FusedOptions::new(vec!["hbm".into(), "vmem".into()]).validate().is_ok());
    assert!(FusedOptions::new(vec!["".into()]).validate().is_err());
}
