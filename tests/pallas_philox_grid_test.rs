use jax::experimental::pallas::ops::tpu::random::philox::{
    validate_philox_grid, BLOCK_SIZE,
};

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
