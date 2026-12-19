//! Port of core cases from `jax/tests/custom_partitioning_test.py`.
use jax::experimental::custom_partitioning::CustomPartitioningOptions;

#[test]
fn custom_partitioning_options_preserve_fields() {
    let opts = CustomPartitioningOptions::new("part_fn", vec![0, 2]);
    assert_eq!(opts.name, "part_fn");
    assert_eq!(opts.static_argnums, vec![0, 2]);
}
