//! Port of core cases from `jax/tests/extend_test.py`.
use jax::_src::random::prng::PrngKey;

#[test]
fn extend_random_key_split() {
    let key = PrngKey::from_seed(7);
    let split = key.split(2);
    assert_ne!(split[0], split[1]);
}
