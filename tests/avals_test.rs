use jax::_src::avals::{BF16, BOOL, C64, C128, F16, F32, F64, FLOAT0, I8, I16, I32, I64, U8, U16, U32, U64};
use jax::_src::dtypes::DType;
use num_bigint::BigInt;

#[test]
fn aval_dtype_constructs_shaped_arrays() {
    let mat = F32.shape(&[2, 3]);
    assert_eq!(mat.dtype(), DType::Float32);
    assert_eq!(mat.shape(), &[BigInt::from(2), BigInt::from(3)]);

    let s = I32.scalar();
    assert_eq!(s.dtype(), DType::Int32);
    assert!(s.shape().is_empty());

    assert_eq!(BOOL.dtype, DType::Bool);
    assert_eq!(I8.dtype, DType::Int8);
    assert_eq!(I16.dtype, DType::Int16);
    assert_eq!(I64.dtype, DType::Int64);
    assert_eq!(U8.dtype, DType::Uint8);
    assert_eq!(U16.dtype, DType::Uint16);
    assert_eq!(U32.dtype, DType::Uint32);
    assert_eq!(U64.dtype, DType::Uint64);
    assert_eq!(BF16.dtype, DType::Bfloat16);
    assert_eq!(F16.dtype, DType::Float16);
    assert_eq!(F64.dtype, DType::Float64);
    assert_eq!(C64.dtype, DType::Complex64);
    assert_eq!(C128.dtype, DType::Complex128);
    assert_eq!(FLOAT0.dtype, DType::Float0);
}
