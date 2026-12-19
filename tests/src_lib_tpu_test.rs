use jax::_src::lib::mosaic_gpu::MOSAIC_GPU_AVAILABLE;
use jax::_src::lib::triton::TRITON_AVAILABLE;
use jax::_src::tpu::TPU_RUNTIME_PRESENT;

#[test]
fn lib_and_tpu_availability_flags_compile() {
    assert!(!MOSAIC_GPU_AVAILABLE);
    assert!(!TRITON_AVAILABLE);
    assert!(!TPU_RUNTIME_PRESENT);
}
