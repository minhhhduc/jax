//! Tests for expanded `jax/experimental/mosaic/*` layout (22/22 files).

#[test]
fn mosaic_gpu_submodules_and_constants() {
    assert_eq!(jax::experimental::mosaic::gpu::wgmma::MIN_SM_ARCH, "sm_90a");
    assert_eq!(jax::experimental::mosaic::gpu::tcgen05::MIN_SM_ARCH, "sm_100a");
    assert_eq!(jax::experimental::mosaic::gpu::mma::MMA_WARPGROUP_SIZE, 128);
    assert_eq!(
        jax::experimental::mosaic::gpu::examples::flash_attention::EXAMPLE_NAME,
        "flash_attention"
    );
    assert_eq!(jax::experimental::mosaic::gpu::utils::align_up(10, 8), 16);
}
