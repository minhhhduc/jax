use jax::experimental::pallas::ops::tpu::random::threefry::normalize_random_bits_shapes;

#[test]
fn random_bits_shape_normalization_matches_recursive_source_cases() {
    assert_eq!(
        normalize_random_bits_shapes(32, &[]).unwrap(),
        (vec![1, 1], vec![256, 256])
    );
    assert_eq!(
        normalize_random_bits_shapes(32, &[513]).unwrap(),
        (vec![1, 513], vec![256, 768])
    );
    assert_eq!(
        normalize_random_bits_shapes(32, &[2, 512, 256]).unwrap(),
        (vec![2, 512, 256], vec![2, 512, 256])
    );
    assert_eq!(
        normalize_random_bits_shapes(32, &[2, 500, 257]).unwrap(),
        (vec![2, 500, 257], vec![2, 512, 512])
    );
    assert!(
        normalize_random_bits_shapes(64, &[1])
            .unwrap_err()
            .to_string()
            .contains("Only 32-bit PRNG supported.")
    );
}
