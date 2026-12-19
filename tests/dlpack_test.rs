//! Port of core cases from `jax/tests/dlpack_test.py`.
use jax::dlpack::{is_supported_dtype, MIN_DLPACK_VERSION};
use jax::dtypes::DType;

#[test]
fn dlpack_supported_dtypes() {
    assert!(MIN_DLPACK_VERSION >= (0, 5));
    assert!(is_supported_dtype(DType::Float32));
    assert!(is_supported_dtype(DType::Float64));
    assert!(is_supported_dtype(DType::Bfloat16));
    assert!(is_supported_dtype(DType::Int32));
    assert!(!is_supported_dtype(DType::Float0));
}
