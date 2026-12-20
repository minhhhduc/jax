use jax::_src::pallas::mosaic_gpu::primitives::wgmma_wait_checks;

#[test]
fn wgmma_wait_validates_non_negative_group_count() {
    assert!(wgmma_wait_checks(0).is_ok());
    assert!(wgmma_wait_checks(4).is_ok());
    assert!(wgmma_wait_checks(-1).is_err());
}
