//! Port of `jax/tests/linalg_sharding_test.py`.

use jax::_src::custom_partitioning::CustomPartitioningOptions;

#[test]
fn custom_partitioning_options_type_is_exported() {
    let _ = std::any::type_name::<CustomPartitioningOptions>();
}
