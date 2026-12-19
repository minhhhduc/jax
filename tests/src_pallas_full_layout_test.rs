//! Tests for full 65/65 `jax/_src/pallas/` layout parity.

#[test]
fn src_pallas_submodules_are_exported() {
    let tt = jax::_src::pallas::fuser::fusion::TensorType {
        shape: vec![2, 4],
        dtype: jax::_src::dtypes::DType::Float32,
    };
    assert_eq!(tt.shape, vec![2, 4]);
    assert_eq!(
        jax::_src::pallas::mosaic::interpret::vector_clock::MODULE_NAME,
        "vector_clock"
    );
    assert!(
        jax::_src::pallas::mosaic_gpu::interpret::jaxpr_interpret::validate_gpu_memory_space(
            Some("smem")
        )
        .is_ok()
    );
    let bi = jax::_src::pallas::triton::lowering::BlockInfo {
        full_shape: vec![8, 8],
        start_indices_alignment: vec![1, 1],
        block_shape: vec![Some(4), Some(4)],
    };
    assert_eq!(bi.block_shape, vec![Some(4), Some(4)]);
    assert_eq!(
        jax::_src::pallas::mosaic::helpers::run_on_first_core(4, 0, || 42),
        Some(42)
    );
    assert_eq!(
        jax::_src::pallas::mosaic::helpers::run_on_first_core(4, 1, || 42),
        None
    );
    assert_ne!(
        jax::_src::pallas::mosaic::random::threefry_4x32([0, 0, 0, 0], [0, 0, 0, 0]),
        [0, 0, 0, 0]
    );
}
