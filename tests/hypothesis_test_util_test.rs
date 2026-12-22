//! Port of core cases from `jax/tests/hypothesis_test_util_test.py`.
use jax::_src::hypothesis_test_util::PropertyTestConfig;

#[test]
fn property_test_config_defaults() {
    let cfg = PropertyTestConfig::default();
    assert_eq!(cfg.max_examples, 30);
    assert_eq!(cfg.seed, 0);
}
