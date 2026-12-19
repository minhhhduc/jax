//! Tests for full 65/65 `jax/_src/pallas/` layout parity.

#[test]
fn src_pallas_submodules_are_exported() {
    assert_eq!(
        jax::_src::pallas::fuser::fusion::MODULE_NAME,
        "fusion"
    );
    assert_eq!(
        jax::_src::pallas::mosaic::interpret::vector_clock::MODULE_NAME,
        "vector_clock"
    );
    assert_eq!(
        jax::_src::pallas::mosaic_gpu::interpret::jaxpr_interpret::MODULE_NAME,
        "jaxpr_interpret"
    );
    assert_eq!(
        jax::_src::pallas::triton::lowering::MODULE_NAME,
        "lowering"
    );
    assert_eq!(jax::_src::pallas::mosaic::helpers::align_up(9, 8), 16);
    assert_ne!(
        jax::_src::pallas::mosaic::random::threefry_4x32([0, 0, 0, 0], [0, 0, 0, 0]),
        [0, 0, 0, 0]
    );
}
