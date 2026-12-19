//! Port of core cases from `jax/tests/stateful_rng_test.py`.
use jax::_src::random::stateful_rng::StatefulRng;

#[test]
fn stateful_rng_advances_keys() {
    let mut rng = StatefulRng::new(99);
    let k1 = rng.next_key();
    let k2 = rng.next_key();
    let k3 = rng.next_key();
    assert_ne!(k1, k2);
    assert_ne!(k2, k3);
}
