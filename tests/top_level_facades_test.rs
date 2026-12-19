use jax::custom_batching::CustomVmapOptions;
use jax::distributed::is_initialized;
use jax::dlpack::is_supported_dtype;
use jax::dtypes::DType;
use jax::ffi::FfiCallOptions;
use jax::profiler::ProfileOptions;

#[test]
fn top_level_facades_compile_and_reexport() {
    let _ = CustomVmapOptions::new("f", vec![]);
    let _ = is_initialized();
    assert!(is_supported_dtype(DType::Float32));
    assert_eq!(FfiCallOptions::new("op").target_name, "op");
    let _ = ProfileOptions::default();
}
