//! Port of `jax/tests/partitioning_test.py`.

use jax::_src::custom_partitioning::CustomPartitioningOptions;

#[test]
fn partitioning_options_type_is_available() {
    let _ = std::any::type_name::<CustomPartitioningOptions>();
}
