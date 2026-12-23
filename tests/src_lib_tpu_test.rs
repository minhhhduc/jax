use jax::_src::lib::mosaic_gpu::{
    MOSAIC_GPU_AVAILABLE, bindings_available as mosaic_bindings_available,
};
use jax::_src::lib::triton::{TRITON_AVAILABLE, bindings_available as triton_bindings_available};
use jax::_src::tpu::TPU_RUNTIME_PRESENT;
use std::path::PathBuf;

#[test]
fn lib_and_tpu_availability_flags_compile() {
    assert!(!MOSAIC_GPU_AVAILABLE);
    assert!(!TRITON_AVAILABLE);
    assert!(!mosaic_bindings_available());
    assert!(!triton_bindings_available());
    assert!(!TPU_RUNTIME_PRESENT);
}

#[test]
fn lib_cuda_path_keeps_source_precedence() {
    assert_eq!(
        jax::_src::lib::cuda_path_from_environment(Some("cuda-root"), None),
        Some(PathBuf::from("cuda-root"))
    );
    assert_eq!(jax::_src::lib::cuda_path_from_environment(None, None), None);
}

#[test]
fn lib_profiler_path_reexports_native_frontend_types() {
    let _options = jax::_src::lib::_profiler::ProfileOptions::default();
    assert_eq!(jax::_src::lib::_profiler::active_server_port(), None);
}
