use std::any::Any;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::NdArrayValue;
use jax::_src::random::core::{bernoulli_f64, uniform, uniform_f64};
use jax::_src::random::prng::{PrngKey, key_shape, validate_key_shape};
use jax::_src::random::stateful_rng::StatefulRng;
use jax::_src::random::threefry2x32::threefry_2x32;
use jax::_src::random::threefry4x32::threefry_4x32;

#[test]
fn threefry_prng_is_deterministic_and_bounded() {
    let a = threefry_2x32([0, 42], [0, 0]);
    let b = threefry_2x32([0, 42], [0, 0]);
    let c = threefry_2x32([0, 42], [0, 1]);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(threefry_4x32([0, 1, 2, 3], [0, 0, 0, 1]).len(), 4);

    let key = PrngKey::from_seed(12345);
    let sub = key.split(3);
    assert_eq!(sub.len(), 3);
    assert_ne!(sub[0], sub[1]);

    let samples = uniform_f64(key, 64, -2.0, 5.0);
    assert_eq!(samples.len(), 64);
    assert!(samples.iter().all(|&x| (-2.0..5.0).contains(&x)));

    let bits = bernoulli_f64(key, 32, 0.5);
    assert_eq!(bits.len(), 32);

    let mut rng = StatefulRng::new(7);
    let k1 = rng.next_key();
    let k2 = rng.next_key();
    assert_ne!(k1, k2);
}

#[test]
fn prng_key_shape_contract_matches_source_validation() {
    assert_eq!(key_shape(), &[2]);
    assert!(validate_key_shape(&[2]).is_ok());
    let error = validate_key_shape(&[3]).unwrap_err();
    assert!(error.to_string().contains("invalid PRNG key data"));
}

fn shape(value: &CoreIrValue) -> Vec<usize> {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
        .shape()
        .to_vec()
}

#[test]
fn random_core_facade_preserves_source_key_and_sampler_contracts() {
    let key = jax::_src::random::key(42, None, None).unwrap();
    assert_eq!(shape(&key), vec![2]);
    assert_eq!(jax::_src::random::key_impl(&key).unwrap().name(), "threefry2x32");
    assert_eq!(jax::_src::random::key_dtype(Some("fry")).unwrap().tag(), "fry");

    let samples = uniform(&key, 0.0, 1.0, &[4], jax::_src::dtypes::DType::Float32).unwrap();
    assert_eq!(shape(&samples), vec![4]);
    assert_eq!(shape(&jax::_src::random::clone(&key)), vec![2]);
    assert!(jax::_src::random::resolve_prng_impl(Some("unknown")).is_err());
}
