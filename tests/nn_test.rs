//! Port of core cases from `jax/tests/nn_test.py`.
use jax::nn::initializers::{glorot_uniform, normal, ones, zeros};
use jax::_src::random::prng::PrngKey;

#[test]
fn nn_initializers_shapes_and_stats() {
    assert_eq!(zeros(4), vec![0.0; 4]);
    assert_eq!(ones(3), vec![1.0; 3]);
    let key = PrngKey::from_seed(11);
    assert_eq!(glorot_uniform(key, 4, 8).len(), 32);
    let n = normal(key, 256, 1.0);
    assert_eq!(n.len(), 256);
    assert!(n.iter().all(|v| v.is_finite()));
}
