//! Port of core cases from `jax/tests/custom_api_test.py`.
use jax::_src::custom_batching::CustomVmapOptions;
use jax::_src::custom_partitioning::CustomPartitioningOptions;

#[test]
fn custom_api_option_builders() {
    let cv = CustomVmapOptions::new("my_vmap", vec![1]);
    assert_eq!(cv.nondiff_argnums, vec![1]);
    let cp = CustomPartitioningOptions::new("my_part", vec![0]);
    assert_eq!(cp.static_argnums, vec![0]);
}
