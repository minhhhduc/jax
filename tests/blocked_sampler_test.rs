//! Port of core cases from `jax/tests/blocked_sampler_test.py`.
use jax::_src::blocked_sampler::{block_bounds, num_blocks};

#[test]
fn blocked_sampler_bounds() {
    assert_eq!(num_blocks(17, 5), 4);
    assert_eq!(num_blocks(10, 0), 0);
    assert_eq!(block_bounds(0, 5, 17), (0, 5));
    assert_eq!(block_bounds(3, 5, 17), (15, 17));
    assert_eq!(block_bounds(9, 5, 17), (17, 17));
}
