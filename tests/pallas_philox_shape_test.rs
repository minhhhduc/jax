use jax::experimental::pallas::ops::tpu::random::philox::{
    normalize_count_shapes, validate_offset_shape, validate_random_bits_width,
};

#[test]
fn philox_shape_and_argument_contracts_match_source() {
    assert_eq!(normalize_count_shapes(&[]).unwrap(), (vec![1, 1], vec![256, 256]));
    assert_eq!(
        normalize_count_shapes(&[513]).unwrap(),
        (vec![1, 513], vec![256, 768])
    );
    assert_eq!(
        normalize_count_shapes(&[2, 512, 256]).unwrap(),
        (vec![2, 512, 256], vec![2, 512, 256])
    );
    assert_eq!(
        normalize_count_shapes(&[2, 500, 257]).unwrap(),
        (vec![2, 500, 257], vec![2, 512, 512])
    );
    assert!(validate_random_bits_width(32).is_ok());
    assert!(
        validate_random_bits_width(64)
            .unwrap_err()
            .to_string()
            .contains("Only 32-bit PRNG supported.")
    );
    assert!(validate_offset_shape(&[]).is_ok());
    assert!(
        validate_offset_shape(&[1])
            .unwrap_err()
            .to_string()
            .contains("Offset must be scalar, got [1]")
    );
}
