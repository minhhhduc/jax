//! Port of `jax/tests/array_interoperability_test.py` (DLPack dtype support).

use jax::_src::dlpack::is_supported_dtype;
use jax::_src::dtypes::DType;

#[test]
fn dlpack_supports_standard_float_and_int_dtypes() {
    assert!(is_supported_dtype(DType::Float32));
    assert!(is_supported_dtype(DType::Float64));
    assert!(is_supported_dtype(DType::Int32));
}
