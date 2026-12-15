use jax::_src::abstract_arrays::{
    masked_array_error, shaped_abstractify, shaped_abstractify_bool, shaped_abstractify_complex,
    shaped_abstractify_float, shaped_abstractify_int, shaped_abstractify_typed_array,
};
use jax::_src::core::{ShapedArray, SourceErrorClass};
use jax::_src::dtypes::{DType, DtypeConfig};

#[test]
fn abstract_arrays_respects_x64_weak_types_and_overflow() {
    let x32 = DtypeConfig::default();
    let x64 = DtypeConfig {
        enable_x64: true,
        ..x32
    };

    let b = shaped_abstractify(&true, &x32).unwrap();
    assert_eq!(b, shaped_abstractify_bool());
    assert_eq!(b.dtype(), DType::Bool);
    assert!(!b.weak_type());

    let i_x32 = shaped_abstractify(&42_i64, &x32).unwrap();
    assert_eq!(i_x32.dtype(), DType::Int32);
    assert!(i_x32.weak_type());
    let i_x64 = shaped_abstractify(&42_i64, &x64).unwrap();
    assert_eq!(i_x64.dtype(), DType::Int64);
    assert!(i_x64.weak_type());

    let overflow_x32 = shaped_abstractify_int(i128::from(i64::MAX), &x32).unwrap_err();
    assert_eq!(overflow_x32.class, SourceErrorClass::OverflowError);
    let overflow_x64 = shaped_abstractify_int(i128::MAX, &x64).unwrap_err();
    assert_eq!(overflow_x64.class, SourceErrorClass::OverflowError);

    assert_eq!(shaped_abstractify_float(&x32).dtype(), DType::Float32);
    assert_eq!(shaped_abstractify_float(&x64).dtype(), DType::Float64);
    assert!(shaped_abstractify_float(&x32).weak_type());

    assert_eq!(shaped_abstractify_complex(&x32).dtype(), DType::Complex64);
    assert_eq!(shaped_abstractify_complex(&x64).dtype(), DType::Complex128);
    assert!(shaped_abstractify_complex(&x64).weak_type());

    let arr = shaped_abstractify_typed_array([2, 4], DType::Float64, &x32);
    assert_eq!(arr.dtype(), DType::Float32);
    assert!(!arr.weak_type());
    assert_eq!(arr.shape(), &[2, 4]);

    let via_macro = jax::macros::_src::abstract_arrays::shaped_abstractify!(&arr, &x32).unwrap();
    assert_eq!(via_macro, arr);

    let masked_err = masked_array_error();
    assert_eq!(masked_err.class, SourceErrorClass::ValueError);
    assert_eq!(
        jax::macros::_src::abstract_arrays::masked_array_error!().class,
        SourceErrorClass::ValueError
    );

    let f32_scalar = shaped_abstractify(&3.0_f32, &x32).unwrap();
    assert_eq!(f32_scalar.dtype(), DType::Float32);
    assert!(!f32_scalar.weak_type());
}

#[test]
fn public_avals_constants_construct_expected_shaped_arrays() {
    use jax::avals;

    assert_eq!(
        avals::f32.shaped([2, 3]),
        ShapedArray::new([2, 3], DType::Float32, false)
    );
    assert_eq!(
        avals::F32.scalar(),
        ShapedArray::new([], DType::Float32, false)
    );
    assert_eq!(avals::bool_.scalar().dtype(), DType::Bool);
    assert_eq!(avals::i2.scalar().dtype(), DType::Int2);
    assert_eq!(avals::i4.scalar().dtype(), DType::Int4);
    assert_eq!(avals::i8.scalar().dtype(), DType::Int8);
    assert_eq!(avals::i16.scalar().dtype(), DType::Int16);
    assert_eq!(avals::i32.scalar().dtype(), DType::Int32);
    assert_eq!(avals::i64.scalar().dtype(), DType::Int64);
    assert_eq!(avals::u2.scalar().dtype(), DType::Uint2);
    assert_eq!(avals::u4.scalar().dtype(), DType::Uint4);
    assert_eq!(avals::u8.scalar().dtype(), DType::Uint8);
    assert_eq!(avals::u16.scalar().dtype(), DType::Uint16);
    assert_eq!(avals::u32.scalar().dtype(), DType::Uint32);
    assert_eq!(avals::u64.scalar().dtype(), DType::Uint64);
    assert_eq!(avals::bf16.scalar().dtype(), DType::Bfloat16);
    assert_eq!(avals::f16.scalar().dtype(), DType::Float16);
    assert_eq!(avals::f64.scalar().dtype(), DType::Float64);
    assert_eq!(avals::c64.scalar().dtype(), DType::Complex64);
    assert_eq!(avals::c128.scalar().dtype(), DType::Complex128);
    assert_eq!(avals::float0.scalar().dtype(), DType::Float0);

    let m = jax::macros::_src::avals::shaped!(avals::bf16, [4, 5]);
    assert_eq!(m, ShapedArray::new([4, 5], DType::Bfloat16, false));
}
