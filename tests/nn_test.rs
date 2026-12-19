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

#[test]
fn extra_initializers_work() {
    use jax::_src::nn::initializers::{compute_fans, delta_orthogonal, orthogonal, truncated_normal};
    let key = PrngKey::from_seed(42);
    assert_eq!(compute_fans(&[3, 3, 16, 32], -2, -1), (144, 288));
    let tn = truncated_normal(key, 64, 0.5, -2.0, 2.0);
    assert_eq!(tn.len(), 64);
    assert!(tn.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    let o = orthogonal(key, 4, 4, 1.0);
    assert_eq!(o.len(), 16);
    assert!(o.iter().all(|v| v.is_finite()));
    let d = delta_orthogonal(key, 3, 2.0);
    assert_eq!(d.len(), 9);
}
