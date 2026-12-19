//! Tests for expanded `jax/experimental/pallas/*` layout (42/42 non-test files).

#[test]
fn experimental_pallas_ops_and_random_reexports() {
    assert_eq!(
        jax::experimental::pallas::ops::gpu::attention_mgpu::KERNEL_NAME,
        "attention_mgpu"
    );
    assert_eq!(
        jax::experimental::pallas::ops::tpu::flash_attention::KERNEL_NAME,
        "flash_attention"
    );
    assert_eq!(
        jax::experimental::pallas::ops::tpu::megablox::gmm::KERNEL_NAME,
        "gmm"
    );
    assert_eq!(
        jax::experimental::pallas::ops::tpu::splash_attention::splash_attention_kernel::KERNEL_NAME,
        "splash_attention_kernel"
    );
    let p = jax::experimental::pallas::ops::tpu::random::philox::philox_4x32([0, 0], [0, 0, 0, 0]);
    let t = jax::experimental::pallas::ops::tpu::random::threefry::threefry_4x32([0, 0, 0, 0], [0, 0, 0, 0]);
    assert_ne!(p, [0, 0, 0, 0]);
    assert_ne!(t, [0, 0, 0, 0]);
}
