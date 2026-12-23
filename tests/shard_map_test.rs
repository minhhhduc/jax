//! Port of core cases from `jax/tests/shard_map_test.py`.
use jax::experimental::shard_map::ShardMapOptions;

#[test]
fn shard_map_defaults() {
    let opts = ShardMapOptions::default();
    assert!(opts.check_rep);
    assert!(opts.auto_axes.is_empty());
}
