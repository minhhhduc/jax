//! Port of core cases from `jax/tests/stateful_rng_test.py`.
use jax::_src::random::stateful_rng::{StatefulRng, canonicalize_size};
use jax::experimental::random::stateful_rng_with_impl;

#[test]
fn stateful_rng_advances_keys() {
    let mut rng = StatefulRng::new(99);
    let k1 = rng.next_key();
    let k2 = rng.next_key();
    let k3 = rng.next_key();
    assert_eq!(
        k1,
        jax::_src::random::prng::PrngKey::from_seed(99).fold_in(0)
    );
    assert_eq!(
        k2,
        jax::_src::random::prng::PrngKey::from_seed(99).fold_in(1)
    );
    assert_ne!(k1, k2);
    assert_ne!(k2, k3);
}

#[test]
fn stateful_rng_shapes_and_children_match_source_contract() {
    assert_eq!(
        canonicalize_size(None, &[&[2, 1], &[1, 3]]).unwrap(),
        [2, 3]
    );
    assert!(canonicalize_size(None, &[&[2], &[3]]).is_err());

    let mut rng = StatefulRng::new(7);
    assert_eq!(rng.uniform(0.0, 1.0, Some(&[4])).unwrap().len(), 4);
    assert_eq!(rng.random(Some(&[2, 2])).unwrap().len(), 4);
    assert_eq!(rng.spawn(3).unwrap().len(), 3);
    assert!(stateful_rng_with_impl(7, Some("threefry2x32")).is_ok());
    assert!(stateful_rng_with_impl(7, Some("unknown")).is_err());
}
