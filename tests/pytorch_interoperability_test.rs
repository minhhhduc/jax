//! Port of `jax/tests/pytorch_interoperability_test.py` (DLPack dtype boundary).

use jax::_src::dlpack::is_supported_dtype;
use jax::_src::dtypes::DType;

#[test]
fn interop_dlpack_dtype_check() {
    assert!(is_supported_dtype(DType::Float32));
    assert!(is_supported_dtype(DType::Bfloat16));
}
