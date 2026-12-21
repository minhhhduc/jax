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
    assert_eq!(jax::experimental::mosaic::gpu::utils::align_up(10, 8).unwrap(), 16);
}

#[test]
fn mosaic_gpu_src_package_reexports_compiler_params() {
    assert_eq!(
        jax::_src::pallas::mosaic_gpu::MosaicGpuCompilerParams::default().num_stages,
        0
    );
}

#[test]
fn extend_src_package_keeps_random_facade() {
    assert_ne!(
        jax::_src::extend::random::threefry2x32::threefry_2x32([1, 2], &[0, 0]),
        [0, 0]
    );
}
