use jax::experimental::pallas::ops::tpu::random::philox::{
    validate_philox_grid, BLOCK_SIZE,
};
use jax::experimental::pallas::ops::tpu::random::threefry::validate_threefry_grid;

#[test]
fn philox_grid_validation_matches_kernel_shape_contract() {
    assert_eq!(
        validate_philox_grid(&[2, 512, 256], BLOCK_SIZE).unwrap(),
        vec![2, 2, 1]
    );
    assert!(validate_philox_grid(&[2, 500, 256], BLOCK_SIZE).is_err());
    assert!(validate_philox_grid(&[256], BLOCK_SIZE).is_err());
    assert!(validate_philox_grid(&[u32::MAX as usize + 1, 256], BLOCK_SIZE).is_err());
}

#[test]
fn random_grid_shape_product_overflow_is_reported() {
    let shape = [usize::MAX; 3];
    let philox_error = validate_philox_grid(&shape, BLOCK_SIZE).unwrap_err();
    assert_eq!(
        philox_error.source_class(),
        Some(jax::_src::core::SourceErrorClass::OverflowError)
    );
    let threefry_error = validate_threefry_grid(&shape, BLOCK_SIZE).unwrap_err();
    assert_eq!(
        threefry_error.source_class(),
        Some(jax::_src::core::SourceErrorClass::OverflowError)
    );
}
