//! Port of `jax/tests/random_lax_test.py` (uniform and bernoulli sampling).

use jax::_src::random::core::uniform_f64;
use jax::_src::random::prng::PrngKey;

#[test]
fn uniform_f64_stays_within_bounds_and_is_reproducible() {
    let k = PrngKey::from_seed(123);
    let u1 = uniform_f64(k, 32, 0.0, 1.0);
    let u2 = uniform_f64(k, 32, 0.0, 1.0);
    assert_eq!(u1, u2);
    assert!(u1.iter().all(|&v| (0.0..1.0).contains(&v)));
}
