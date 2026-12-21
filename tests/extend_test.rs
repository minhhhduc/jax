//! Port of core cases from `jax/tests/extend_test.py`.
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::extend::random::define_prng_impl;
use jax::_src::random::prng::PrngKey;

#[test]
fn extend_random_key_split() {
    let key = PrngKey::from_seed(7);
    let split = key.split(2);
    assert_ne!(split[0], split[1]);
}

#[test]
fn extend_random_define_prng_impl_contract() {
    let spec = define_prng_impl(
        vec![2],
        |value: &CoreIrValue| Ok(value.clone()),
        |value: &CoreIrValue, _shape: &[usize]| Ok(value.clone()),
        |value: &CoreIrValue, _width: u32, _shape: &[usize]| Ok(value.clone()),
        |value: &CoreIrValue, _data: u32| Ok(value.clone()),
        "threefry2x32",
        "fry",
    );
    assert_eq!(spec.key_shape(), &[2]);
    assert_eq!(spec.name(), "threefry2x32");
    assert_eq!(spec.tag(), "fry");

    let value: CoreIrValue = Arc::new(17_u32);
    assert_eq!(
        *spec
            .random_bits(&value, 32, &[1])
            .unwrap()
            .downcast::<u32>()
            .unwrap(),
        17
    );
    assert_eq!(spec, spec.clone());
}
