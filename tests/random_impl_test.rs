//! Port of `jax/tests/random_impl_test.py` (Threefry PRNG determinism).

use jax::_src::random::prng::PrngKey;

#[test]
fn threefry_key_split_is_deterministic_and_distinct() {
    let k = PrngKey::from_seed(42);
    let s1 = k.split(2);
    let s2 = k.split(2);
    assert_eq!(s1, s2);
    assert_ne!(s1[0], s1[1]);
}
