//! Tests for deepened Philox-2x32/4x32, RBG, and Pallas helper modules.

use jax::_src::pallas::einshape::validate_einshape_spec;
use jax::_src::pallas::helpers::{align_down, align_up, is_power_of_2, prod_usize};
use jax::_src::dtypes::DType;
use jax::_src::pallas::hlo_interpreter::{LogicalDType, get_next_indices, logical_to_interpret_mode_dtype};
use jax::_src::random::philox2x32::philox_2x32;
use jax::_src::random::philox4x32::philox_4x32;
use jax::_src::random::rbg::{rbg_uniform_f64, PrngKey};

#[test]
fn philox_and_rbg_are_deterministic_and_bounded() {
    let a = philox_2x32(1, [2, 3]);
    let b = philox_2x32(1, [2, 3]);
    assert_eq!(a, b);
    assert_ne!(a, [2, 3]);

    let p = philox_4x32([0, 0], [0, 0, 0, 0]);
    assert_eq!(p, philox_4x32([0, 0], [0, 0, 0, 0]));
    assert_ne!(p, [0, 0, 0, 0]);

    let u = rbg_uniform_f64(PrngKey::from_seed(7), 32, -2.0, 5.0);
    assert_eq!(u.len(), 32);
    assert!(u.iter().all(|&v| (-2.0..5.0).contains(&v)));
}

#[test]
fn pallas_helpers_einshape_and_hlo_interpreter() {
    assert!(is_power_of_2(16));
    assert!(!is_power_of_2(12));
    assert_eq!(align_up(13, 8).unwrap(), 16);
    assert_eq!(align_down(13, 8).unwrap(), 8);
    assert_eq!(prod_usize(&[2, 3, 4]), 24);

    assert_eq!(validate_einshape_spec("ab->ba").unwrap(), ("ab", "ba"));
    assert!(validate_einshape_spec("invalid").is_err());

    assert_eq!(
        logical_to_interpret_mode_dtype(LogicalDType::Semaphore),
        DType::Int16
    );
    assert_eq!(
        logical_to_interpret_mode_dtype(LogicalDType::Builtin(DType::Float32)),
        DType::Float32
    );
    assert_eq!(get_next_indices(&[2, 2], &[0, 1]), vec![1, 0]);
    assert_eq!(get_next_indices(&[2, 2], &[1, 1]), vec![0, 0]);
}
