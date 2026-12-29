//! Tests for `src/_src/ndarray_host.rs` (approved reference/test substrate).

use num_complex::{Complex32, Complex64};

use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{
    BinOp, NdArrayScalar, NdArrayValue, NdArrayValueError, NdArrayStorage, ReduceOp,
    SUPPORTED_DTYPES, UnOp, broadcast_shapes, numpy_result_type,
};

fn f64_values(array: &NdArrayValue) -> Vec<f64> {
    match array.storage() {
        NdArrayStorage::F64(values) => values.clone(),
        NdArrayStorage::F32(values) => values.iter().map(|v| f64::from(*v)).collect(),
        other => panic!("expected float storage, found {:?}", other.dtype()),
    }
}

/// Canonical scalar holding `2` in every accumulator dtype reductions can pick.
fn two_like(dtype: DType) -> NdArrayScalar {
    match dtype {
        DType::Float32 => NdArrayScalar::F32(2.0),
        DType::Float64 => NdArrayScalar::F64(2.0),
        DType::Complex64 => NdArrayScalar::C64(Complex32::new(2.0, 0.0)),
        DType::Complex128 => NdArrayScalar::C128(Complex64::new(2.0, 0.0)),
        DType::Uint64 => NdArrayScalar::U64(2),
        _ => NdArrayScalar::I64(2),
    }
}

/// Canonical scalar holding `1` in every dtype `mean` can pick.
fn mean_one_like(dtype: DType) -> NdArrayScalar {
    match dtype {
        DType::Float32 => NdArrayScalar::F32(1.0),
        DType::Complex64 => NdArrayScalar::C64(Complex32::new(1.0, 0.0)),
        DType::Complex128 => NdArrayScalar::C128(Complex64::new(1.0, 0.0)),
        _ => NdArrayScalar::F64(1.0),
    }
}

/// Build a filled array and reinterpret it as `dtype` (matching `np.full` + astype).
fn filled(shape: Vec<usize>, dtype: DType, value: NdArrayScalar) -> NdArrayValue {
    NdArrayValue::full(shape, value).unwrap().cast(dtype).unwrap()
}

fn sum_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Bool | DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => DType::Int64,
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => DType::Uint64,
        other => other,
    }
}

fn mean_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Float32 => DType::Float32,
        DType::Complex64 => DType::Complex64,
        DType::Complex128 => DType::Complex128,
        _ => DType::Float64,
    }
}

#[test]
fn promotion_matches_numpy_rules() {
    assert_eq!(
        numpy_result_type(&[DType::Int32, DType::Float32]).unwrap(),
        DType::Float64
    );
    assert_eq!(
        numpy_result_type(&[DType::Int16, DType::Float32]).unwrap(),
        DType::Float32
    );
    assert_eq!(
        numpy_result_type(&[DType::Uint8, DType::Int8]).unwrap(),
        DType::Int16
    );
    assert_eq!(
        numpy_result_type(&[DType::Uint16, DType::Int8]).unwrap(),
        DType::Int32
    );
    assert_eq!(
        numpy_result_type(&[DType::Uint32, DType::Int32]).unwrap(),
        DType::Int64
    );
    assert_eq!(
        numpy_result_type(&[DType::Uint64, DType::Int64]).unwrap(),
        DType::Float64
    );
    assert_eq!(
        numpy_result_type(&[DType::Float32, DType::Complex64]).unwrap(),
        DType::Complex64
    );
    assert_eq!(
        numpy_result_type(&[DType::Float64, DType::Complex64]).unwrap(),
        DType::Complex128
    );
    assert_eq!(
        numpy_result_type(&[DType::Int32, DType::Complex64]).unwrap(),
        DType::Complex128
    );
    assert_eq!(
        numpy_result_type(&[DType::Bool, DType::Int8]).unwrap(),
        DType::Int8
    );
    let error = NdArrayValue::zeros(vec![1], DType::Bfloat16).unwrap_err();
    assert_eq!(error, NdArrayValueError::UnsupportedDtype(DType::Bfloat16));
}

#[test]
fn creation_metadata_and_bytes() {
    let array = NdArrayValue::zeros(vec![2, 3], DType::Float32).unwrap();
    assert_eq!(array.shape(), &[2, 3]);
    assert_eq!(array.dtype(), DType::Float32);
    assert_eq!(array.size(), 6);
    assert_eq!(array.ndim(), 2);
    assert!(!array.is_scalar());

    let one = NdArrayValue::from_vec_i32(vec![1]);
    assert_eq!(one.to_bytes(), vec![1, 0, 0, 0]);
    let scalar = NdArrayValue::from_vec_f64(vec![2.5]);
    assert_eq!(
        scalar.scalar_value().unwrap(),
        jax::_src::ndarray_host::NdArrayScalar::F64(2.5)
    );
    assert_eq!(scalar.to_bigint().unwrap(), num_bigint::BigInt::from(2));

    assert!(NdArrayValue::from_vec_f32(vec![1.0]).array_equal(&NdArrayValue::from_vec_f32(vec![1.0])));
    assert!(!NdArrayValue::from_vec_f32(vec![1.0]).array_equal(&NdArrayValue::from_vec_f64(vec![1.0])));
}

#[test]
fn shape_operations_are_row_major() {
    let array = NdArrayValue::from_vec_i32((0..6).collect());
    let reshaped = array.reshape(&[2, 3]).unwrap();
    assert_eq!(reshaped.shape(), &[2, 3]);
    let inferred = array.reshape(&[3, -1]).unwrap();
    assert_eq!(inferred.shape(), &[3, 2]);
    assert!(matches!(
        array.reshape(&[4]).unwrap_err(),
        NdArrayValueError::ShapeSizeMismatch { .. }
    ));

    let matrix = NdArrayValue::from_vec_i32(vec![1, 2, 3, 4, 5, 6])
        .reshape(&[2, 3])
        .unwrap();
    let transposed = matrix.transpose(None).unwrap();
    assert_eq!(transposed.shape(), &[3, 2]);
    match transposed.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 4, 2, 5, 3, 6]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let row = NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0]);
    let broadcast = row.broadcast_to(&[2, 3]).unwrap();
    assert_eq!(broadcast.shape(), &[2, 3]);
    assert_eq!(f64_values(&broadcast), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    assert_eq!(broadcast_shapes(&[2, 1], &[1, 3]).unwrap(), vec![2, 3]);
    assert!(broadcast_shapes(&[2, 2], &[3]).is_err());
    assert!(row.broadcast_to(&[2, 2]).is_err());

    // A column broadcast keeps each element repeated across the row axis.
    let column = NdArrayValue::from_vec_i32(vec![1, 2])
        .reshape(&[2, 1])
        .unwrap();
    let grid = column.broadcast_to(&[2, 3]).unwrap();
    match grid.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 1, 1, 2, 2, 2]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn casts_follow_c_style_truncation_and_wrapping() {
    let float = NdArrayValue::from_vec_f64(vec![1.9, -1.9]);
    match float.cast(DType::Int32).unwrap().storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, -1]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let ints = NdArrayValue::from_vec_i32(vec![300]);
    match ints.cast(DType::Uint8).unwrap().storage() {
        NdArrayStorage::U8(values) => assert_eq!(values, &vec![44]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let negative = NdArrayValue::from_vec_i64(vec![-1]);
    match negative.cast(DType::Uint32).unwrap().storage() {
        NdArrayStorage::U32(values) => assert_eq!(values, &vec![4_294_967_295]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let bools = NdArrayValue::from_vec_bool(vec![true, false]);
    match bools.cast(DType::Int64).unwrap().storage() {
        NdArrayStorage::I64(values) => assert_eq!(values, &vec![1, 0]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn integer_binary_semantics_match_numpy() {
    let a = NdArrayValue::from_vec_i8(vec![127]);
    let b = NdArrayValue::from_vec_i8(vec![1]);
    match a.binary(&b, BinOp::Add).unwrap().storage() {
        NdArrayStorage::I8(values) => assert_eq!(values, &vec![-128]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let seven = NdArrayValue::from_vec_i32(vec![7]);
    let minus_seven = NdArrayValue::from_vec_i32(vec![-7]);
    let two = NdArrayValue::from_vec_i32(vec![2]);
    let minus_two = NdArrayValue::from_vec_i32(vec![-2]);
    assert_eq!(
        seven
            .binary(&two, BinOp::FloorDivide)
            .unwrap()
            .to_bigint()
            .unwrap(),
        num_bigint::BigInt::from(3)
    );
    assert_eq!(
        minus_seven
            .binary(&two, BinOp::FloorDivide)
            .unwrap()
            .to_bigint()
            .unwrap(),
        num_bigint::BigInt::from(-4)
    );
    assert_eq!(
        seven
            .binary(&minus_two, BinOp::FloorDivide)
            .unwrap()
            .to_bigint()
            .unwrap(),
        num_bigint::BigInt::from(-4)
    );
    assert_eq!(
        seven
            .binary(&minus_two, BinOp::Remainder)
            .unwrap()
            .to_bigint()
            .unwrap(),
        num_bigint::BigInt::from(-1)
    );
    assert_eq!(
        minus_seven
            .binary(&two, BinOp::Remainder)
            .unwrap()
            .to_bigint()
            .unwrap(),
        num_bigint::BigInt::from(1)
    );
    let divided = seven.binary(&two, BinOp::TrueDivide).unwrap();
    assert_eq!(divided.dtype(), DType::Float64);
    assert_eq!(f64_values(&divided), vec![3.5]);

    let power = two
        .binary(&NdArrayValue::from_vec_i32(vec![10]), BinOp::Power)
        .unwrap();
    assert_eq!(power.to_bigint().unwrap(), num_bigint::BigInt::from(1024));
    // Python JAX/XLA: integer power with a negative exponent returns 0 for |base|>1.
    let negative_power = two
        .binary(&NdArrayValue::from_vec_i32(vec![-1]), BinOp::Power)
        .unwrap();
    assert_eq!(
        negative_power.to_bigint().unwrap(),
        num_bigint::BigInt::from(0)
    );

    let promoted = NdArrayValue::from_vec_u8(vec![250])
        .binary(&NdArrayValue::from_vec_i8(vec![10]), BinOp::Add)
        .unwrap();
    assert_eq!(promoted.dtype(), DType::Int16);
    assert_eq!(promoted.to_bigint().unwrap(), num_bigint::BigInt::from(260));

    let left = NdArrayValue::from_vec_bool(vec![true]);
    let right = NdArrayValue::from_vec_bool(vec![false]);
    match left.binary(&right, BinOp::Add).unwrap().storage() {
        NdArrayStorage::Bool(values) => assert_eq!(values, &vec![true]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let subtract = left.binary(&right, BinOp::Subtract).unwrap_err();
    assert!(subtract.to_string().contains("boolean subtract"));
}

#[test]
fn float_and_comparison_semantics_match_numpy() {
    let nan = NdArrayValue::from_vec_f64(vec![f64::NAN]);
    let one = NdArrayValue::from_vec_f64(vec![1.0]);
    let maximum = nan.binary(&one, BinOp::Maximum).unwrap();
    assert!(f64_values(&maximum)[0].is_nan());
    let minimum = nan.binary(&one, BinOp::Minimum).unwrap();
    assert!(f64_values(&minimum)[0].is_nan());

    let less = nan.binary(&one, BinOp::Less).unwrap();
    match less.storage() {
        NdArrayStorage::Bool(values) => assert_eq!(values, &vec![false]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let equal = nan.binary(&nan, BinOp::Equal).unwrap();
    match equal.storage() {
        NdArrayStorage::Bool(values) => assert_eq!(values, &vec![false]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let remainder = NdArrayValue::from_vec_f64(vec![7.5])
        .binary(&NdArrayValue::from_vec_f64(vec![-2.0]), BinOp::Remainder)
        .unwrap();
    assert_eq!(f64_values(&remainder), vec![-0.5]);

    let ordering = NdArrayValue::from_vec_c64(vec![Complex32::new(1.0, 2.0), Complex32::new(1.0, 2.0)])
        .binary(
            &NdArrayValue::from_vec_c64(vec![Complex32::new(2.0, 0.0), Complex32::new(1.0, 1.0)]),
            BinOp::Less,
        )
        .unwrap();
    match ordering.storage() {
        NdArrayStorage::Bool(values) => assert_eq!(values, &vec![true, false]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn unary_semantics_match_numpy() {
    let minimum = NdArrayValue::from_vec_i8(vec![-128]);
    match minimum.unary(UnOp::Negative).unwrap().storage() {
        NdArrayStorage::I8(values) => assert_eq!(values, &vec![-128]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let negative_zero = NdArrayValue::from_vec_f64(vec![-0.0]);
    assert_eq!(
        f64_values(&negative_zero.unary(UnOp::Sign).unwrap()),
        vec![0.0]
    );

    let ints = NdArrayValue::from_vec_i32(vec![4]);
    let sqrt = ints.unary(UnOp::Sqrt).unwrap();
    assert_eq!(sqrt.dtype(), DType::Float64);
    assert_eq!(f64_values(&sqrt), vec![2.0]);

    let complex = NdArrayValue::from_vec_c64(vec![Complex32::new(3.0, 4.0)]);
    let magnitude = complex.unary(UnOp::Abs).unwrap();
    assert_eq!(magnitude.dtype(), DType::Float32);
    match magnitude.storage() {
        NdArrayStorage::F32(values) => assert_eq!(values, &vec![5.0]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let values = NdArrayValue::from_vec_f64(vec![f64::INFINITY, f64::NAN, 1.0]);
    let is_finite = values.unary(UnOp::IsFinite).unwrap();
    match is_finite.storage() {
        NdArrayStorage::Bool(flags) => assert_eq!(flags, &vec![false, false, true]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let bools = NdArrayValue::from_vec_bool(vec![true, false]);
    let negated = bools.unary(UnOp::BitwiseNot).unwrap();
    match negated.storage() {
        NdArrayStorage::Bool(flags) => assert_eq!(flags, &vec![false, true]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}
#[test]
fn reductions_follow_numpy_accumulators() {
    let ints = NdArrayValue::from_vec_i32(vec![1, 2, 3, 4])
        .reshape(&[2, 2])
        .unwrap();
    let total = ints.sum(None, false).unwrap();
    assert_eq!(total.dtype(), DType::Int64);
    assert!(total.shape().is_empty());
    assert_eq!(total.to_bigint().unwrap(), num_bigint::BigInt::from(10));

    let column = ints.sum(Some(&[0]), false).unwrap();
    assert_eq!(column.shape(), &[2]);
    match column.storage() {
        NdArrayStorage::I64(values) => assert_eq!(values, &vec![4, 6]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let kept = ints.sum(Some(&[1]), true).unwrap();
    assert_eq!(kept.shape(), &[2, 1]);
    match kept.storage() {
        NdArrayStorage::I64(values) => assert_eq!(values, &vec![3, 7]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let bools = NdArrayValue::from_vec_bool(vec![true, true]);
    let bool_sum = bools.sum(None, false).unwrap();
    assert_eq!(bool_sum.dtype(), DType::Int64);
    assert_eq!(bool_sum.to_bigint().unwrap(), num_bigint::BigInt::from(2));

    let product = NdArrayValue::from_vec_i32(vec![2, 3])
        .prod(None, false)
        .unwrap();
    assert_eq!(product.to_bigint().unwrap(), num_bigint::BigInt::from(6));

    let floats = NdArrayValue::from_vec_f32(vec![1.5, 2.5]);
    let mean = floats.mean(None, false).unwrap();
    assert_eq!(mean.dtype(), DType::Float32);
    match mean.storage() {
        NdArrayStorage::F32(values) => assert_eq!(values, &vec![2.0]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let maximum = NdArrayValue::from_vec_f64(vec![1.0, f64::NAN])
        .max(None, false)
        .unwrap();
    assert!(f64_values(&maximum)[0].is_nan());
    let minimum = NdArrayValue::from_vec_i32(vec![4, -1])
        .min(None, false)
        .unwrap();
    assert_eq!(minimum.to_bigint().unwrap(), num_bigint::BigInt::from(-1));

    let any = NdArrayValue::from_vec_i32(vec![0, 2])
        .any(None, false)
        .unwrap();
    match any.storage() {
        NdArrayStorage::Bool(values) => assert_eq!(values, &vec![true]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let all = NdArrayValue::from_vec_i32(vec![1, 2])
        .all(None, false)
        .unwrap();
    match all.storage() {
        NdArrayStorage::Bool(values) => assert_eq!(values, &vec![true]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let empty = NdArrayValue::from_vec_i32(Vec::new());
    assert_eq!(
        empty.sum(None, false).unwrap().to_bigint().unwrap(),
        num_bigint::BigInt::from(0)
    );
    assert!(empty.max(None, false).is_err());
    assert!(matches!(
        ints.reduce(ReduceOp::Max, Some(&[5]), false).unwrap_err(),
        NdArrayValueError::AxisOutOfBounds { .. }
    ));
}

#[test]
fn where_take_concatenate_stack_and_matmul() {
    let condition = NdArrayValue::from_vec_bool(vec![true, false, true]);
    let x = NdArrayValue::from_vec_i32(vec![1, 2, 3]);
    let y = NdArrayValue::from_vec_f64(vec![10.0, 20.0, 30.0]);
    let selected = NdArrayValue::where_select(&condition, &x, &y).unwrap();
    assert_eq!(selected.dtype(), DType::Float64);
    assert_eq!(f64_values(&selected), vec![1.0, 20.0, 3.0]);

    let matrix = NdArrayValue::from_vec_i32(vec![1, 2, 3, 4, 5, 6])
        .reshape(&[2, 3])
        .unwrap();
    let rows = matrix.take(&[1, 0], 0).unwrap();
    assert_eq!(rows.shape(), &[2, 3]);
    match rows.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![4, 5, 6, 1, 2, 3]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let columns = matrix.take(&[-1], 1).unwrap();
    assert_eq!(columns.shape(), &[2, 1]);
    match columns.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![3, 6]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    assert!(matrix.take(&[5], 0).is_err());

    let left = NdArrayValue::from_vec_i32(vec![1, 2])
        .reshape(&[1, 2])
        .unwrap();
    let right = NdArrayValue::from_vec_i32(vec![3, 4])
        .reshape(&[1, 2])
        .unwrap();
    let joined = NdArrayValue::concatenate(&[left.clone(), right.clone()], 0).unwrap();
    assert_eq!(joined.shape(), &[2, 2]);
    match joined.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 2, 3, 4]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let joined_axis1 = NdArrayValue::concatenate(&[left.clone(), right.clone()], 1).unwrap();
    assert_eq!(joined_axis1.shape(), &[1, 4]);
    match joined_axis1.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 2, 3, 4]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let stacked = NdArrayValue::stack(&[left.clone(), right.clone()], 0).unwrap();
    assert_eq!(stacked.shape(), &[2, 1, 2]);
    let row_like = NdArrayValue::from_vec_i32(vec![1, 2]);
    let other_row = NdArrayValue::from_vec_i32(vec![3, 4]);
    let stacked_axis1 = NdArrayValue::stack(&[row_like, other_row], 1).unwrap();
    assert_eq!(stacked_axis1.shape(), &[2, 2]);
    match stacked_axis1.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 3, 2, 4]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let a = NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0])
        .reshape(&[2, 2])
        .unwrap();
    let b = NdArrayValue::from_vec_f64(vec![5.0, 6.0, 7.0, 8.0])
        .reshape(&[2, 2])
        .unwrap();
    let product = a.matmul(&b).unwrap();
    assert_eq!(product.shape(), &[2, 2]);
    assert_eq!(f64_values(&product), vec![19.0, 22.0, 43.0, 50.0]);

    let dot = NdArrayValue::from_vec_f64(vec![1.0, 2.0])
        .matmul(&NdArrayValue::from_vec_f64(vec![3.0, 4.0]))
        .unwrap();
    assert!(dot.shape().is_empty());
    assert_eq!(f64_values(&dot), vec![11.0]);

    let matrix_vector = a.matmul(&NdArrayValue::from_vec_f64(vec![1.0, 1.0])).unwrap();
    assert_eq!(matrix_vector.shape(), &[2]);
    assert_eq!(f64_values(&matrix_vector), vec![3.0, 7.0]);

    let mismatch = a
        .matmul(
            &NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0])
                .reshape(&[3, 1])
                .unwrap(),
        )
        .unwrap_err();
    assert!(mismatch.to_string().contains("matmul"));

    let complex = NdArrayValue::from_vec_c128(vec![Complex64::new(1.0, 1.0)])
        .matmul(&NdArrayValue::from_vec_c128(vec![Complex64::new(1.0, -1.0)]))
        .unwrap();
    assert_eq!(complex.dtype(), DType::Complex128);
    match complex.storage() {
        NdArrayStorage::C128(values) => assert_eq!(values, &vec![Complex64::new(2.0, 0.0)]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn unsupported_operations_report_explicit_errors() {
    let floats = NdArrayValue::from_vec_f32(vec![1.0]);
    let bitwise = floats
        .binary(&NdArrayValue::from_vec_f32(vec![1.0]), BinOp::BitwiseAnd)
        .unwrap_err();
    assert!(bitwise.to_string().contains("not supported"));

    let ints = NdArrayValue::from_vec_i32(vec![1]);
    // Python JAX/XLA: integer remainder by zero returns zero.
    let remainder = ints
        .binary(&NdArrayValue::from_vec_i32(vec![0]), BinOp::Remainder)
        .unwrap();
    assert_eq!(
        remainder.to_bigint().unwrap(),
        num_bigint::BigInt::from(0)
    );

    assert!(NdArrayValue::full(vec![2], jax::_src::ndarray_host::NdArrayScalar::F64(3.0)).is_ok());
}

#[test]
fn every_supported_dtype_covers_binary_unary_reduce_and_pad() {
    for &dtype in SUPPORTED_DTYPES {
        let ones = NdArrayValue::ones(vec![2], dtype).unwrap();

        let doubled = ones.binary(&ones, BinOp::Add).unwrap();
        assert_eq!(doubled.dtype(), dtype);
        assert_eq!(doubled, filled(vec![2], dtype, two_like(dtype)));

        let conjugated = ones.unary(UnOp::Conjugate).unwrap();
        assert_eq!(conjugated.dtype(), dtype);
        assert_eq!(conjugated, ones);

        let total = ones.sum(None, false).unwrap();
        assert_eq!(total.dtype(), sum_dtype(dtype));
        assert_eq!(
            total,
            NdArrayValue::full(vec![], two_like(sum_dtype(dtype))).unwrap()
        );

        let mean = ones.mean(None, false).unwrap();
        assert_eq!(mean.dtype(), mean_dtype(dtype));
        assert_eq!(
            mean,
            NdArrayValue::scalar(mean_one_like(mean_dtype(dtype))).unwrap()
        );

        let identity = NdArrayValue::ones(vec![], dtype).unwrap();
        assert_eq!(ones.max(None, false).unwrap(), identity);
        assert_eq!(ones.min(None, false).unwrap(), identity);

        let truth = NdArrayValue::ones(vec![], DType::Bool).unwrap();
        assert_eq!(ones.any(None, false).unwrap(), truth);
        assert_eq!(ones.all(None, false).unwrap(), truth);

        let fill = NdArrayValue::zeros(vec![1], dtype).unwrap().scalar_value().unwrap();
        let padded = NdArrayValue::ones(vec![1], dtype)
            .unwrap()
            .pad(&[(1, 1)], &fill)
            .unwrap();
        assert_eq!(padded.shape(), &[3]);
        assert_eq!(
            padded,
            NdArrayValue::concatenate(
                &[
                    NdArrayValue::zeros(vec![1], dtype).unwrap(),
                    NdArrayValue::ones(vec![1], dtype).unwrap(),
                    NdArrayValue::zeros(vec![1], dtype).unwrap(),
                ],
                0,
            )
            .unwrap()
        );

        let updated = NdArrayValue::zeros(vec![3], dtype)
            .unwrap()
            .dynamic_update_slice(&NdArrayValue::ones(vec![2], dtype).unwrap(), &[1])
            .unwrap();
        assert_eq!(updated.shape(), &[3]);
        assert_eq!(
            updated,
            NdArrayValue::concatenate(
                &[
                    NdArrayValue::zeros(vec![1], dtype).unwrap(),
                    NdArrayValue::ones(vec![2], dtype).unwrap(),
                ],
                0,
            )
            .unwrap()
        );
    }
}

#[test]
fn integer_binary_wraps_and_matches_python_floor_division() {
    let i8_bin = |a: i8, b: i8, op: BinOp| {
        NdArrayValue::from_vec_i8(vec![a])
            .binary(&NdArrayValue::from_vec_i8(vec![b]), op)
            .unwrap()
    };
    assert_eq!(i8_bin(127, 1, BinOp::Add).storage(), &NdArrayStorage::I8(vec![-128]));
    assert_eq!(
        i8_bin(100, 2, BinOp::Multiply).storage(),
        &NdArrayStorage::I8(vec![-56])
    );
    assert_eq!(
        i8_bin(-7, 2, BinOp::FloorDivide).storage(),
        &NdArrayStorage::I8(vec![-4])
    );
    assert_eq!(
        i8_bin(7, -2, BinOp::FloorDivide).storage(),
        &NdArrayStorage::I8(vec![-4])
    );
    assert_eq!(
        i8_bin(-7, 2, BinOp::Remainder).storage(),
        &NdArrayStorage::I8(vec![1])
    );
    assert_eq!(
        i8_bin(7, -2, BinOp::Remainder).storage(),
        &NdArrayStorage::I8(vec![-1])
    );
    assert_eq!(
        i8_bin(-7, -2, BinOp::FloorDivide).storage(),
        &NdArrayStorage::I8(vec![3])
    );
    assert_eq!(
        i8_bin(-7, -2, BinOp::Remainder).storage(),
        &NdArrayStorage::I8(vec![-1])
    );
    assert_eq!(i8_bin(-2, 3, BinOp::Power).storage(), &NdArrayStorage::I8(vec![-8]));
    assert_eq!(i8_bin(0, 0, BinOp::Power).storage(), &NdArrayStorage::I8(vec![1]));

    let i16_bin = |a: i16, b: i16, op: BinOp| {
        NdArrayValue::from_vec_i16(vec![a])
            .binary(&NdArrayValue::from_vec_i16(vec![b]), op)
            .unwrap()
    };
    assert_eq!(
        i16_bin(i16::MAX, 1, BinOp::Add).storage(),
        &NdArrayStorage::I16(vec![i16::MIN])
    );
    assert_eq!(
        i16_bin(i16::MIN, -1, BinOp::FloorDivide).storage(),
        &NdArrayStorage::I16(vec![i16::MIN])
    );
    assert_eq!(
        i16_bin(i16::MIN, -1, BinOp::Remainder).storage(),
        &NdArrayStorage::I16(vec![0])
    );

    let i32_bin = |a: i32, b: i32, op: BinOp| {
        NdArrayValue::from_vec_i32(vec![a])
            .binary(&NdArrayValue::from_vec_i32(vec![b]), op)
            .unwrap()
    };
    assert_eq!(
        i32_bin(i32::MAX, 1, BinOp::Add).storage(),
        &NdArrayStorage::I32(vec![i32::MIN])
    );
    assert_eq!(
        i32_bin(-7, 2, BinOp::Remainder).storage(),
        &NdArrayStorage::I32(vec![1])
    );

    let i64_bin = |a: i64, b: i64, op: BinOp| {
        NdArrayValue::from_vec_i64(vec![a])
            .binary(&NdArrayValue::from_vec_i64(vec![b]), op)
            .unwrap()
    };
    assert_eq!(
        i64_bin(i64::MAX, 1, BinOp::Add).storage(),
        &NdArrayStorage::I64(vec![i64::MIN])
    );
    assert_eq!(
        i64_bin(i64::MIN, -1, BinOp::FloorDivide).storage(),
        &NdArrayStorage::I64(vec![i64::MIN])
    );
    assert_eq!(
        i64_bin(i64::MIN, -1, BinOp::Remainder).storage(),
        &NdArrayStorage::I64(vec![0])
    );
    assert_eq!(
        i64_bin(7, 0, BinOp::Remainder).storage(),
        &NdArrayStorage::I64(vec![0])
    );

    let u8_bin = |a: u8, b: u8, op: BinOp| {
        NdArrayValue::from_vec_u8(vec![a])
            .binary(&NdArrayValue::from_vec_u8(vec![b]), op)
            .unwrap()
    };
    assert_eq!(u8_bin(250, 10, BinOp::Add).storage(), &NdArrayStorage::U8(vec![4]));
    assert_eq!(
        u8_bin(20, 13, BinOp::Multiply).storage(),
        &NdArrayStorage::U8(vec![4])
    );
    assert_eq!(
        u8_bin(250, 7, BinOp::FloorDivide).storage(),
        &NdArrayStorage::U8(vec![35])
    );
    assert_eq!(
        u8_bin(250, 7, BinOp::Remainder).storage(),
        &NdArrayStorage::U8(vec![5])
    );
    // XLA integer power wraps in the unsigned dtype.
    assert_eq!(u8_bin(2, 10, BinOp::Power).storage(), &NdArrayStorage::U8(vec![0]));

    let u16_bin = |a: u16, b: u16, op: BinOp| {
        NdArrayValue::from_vec_u16(vec![a])
            .binary(&NdArrayValue::from_vec_u16(vec![b]), op)
            .unwrap()
    };
    assert_eq!(
        u16_bin(u16::MAX, 1, BinOp::Add).storage(),
        &NdArrayStorage::U16(vec![0])
    );
    assert_eq!(
        u16_bin(300, 300, BinOp::Multiply).storage(),
        &NdArrayStorage::U16(vec![24464])
    );

    let u32_bin = |a: u32, b: u32, op: BinOp| {
        NdArrayValue::from_vec_u32(vec![a])
            .binary(&NdArrayValue::from_vec_u32(vec![b]), op)
            .unwrap()
    };
    assert_eq!(
        u32_bin(u32::MAX, 1, BinOp::Add).storage(),
        &NdArrayStorage::U32(vec![0])
    );

    let u64_bin = |a: u64, b: u64, op: BinOp| {
        NdArrayValue::from_vec_u64(vec![a])
            .binary(&NdArrayValue::from_vec_u64(vec![b]), op)
            .unwrap()
    };
    assert_eq!(
        u64_bin(u64::MAX, 1, BinOp::Add).storage(),
        &NdArrayStorage::U64(vec![0])
    );
    assert_eq!(
        u64_bin(4_294_967_296, 4_294_967_296, BinOp::Multiply).storage(),
        &NdArrayStorage::U64(vec![0])
    );
    assert_eq!(
        u64_bin(u64::MAX, 3, BinOp::FloorDivide).storage(),
        &NdArrayStorage::U64(vec![6_148_914_691_236_517_205])
    );
    assert_eq!(
        u64_bin(u64::MAX, 3, BinOp::Remainder).storage(),
        &NdArrayStorage::U64(vec![0])
    );

    let bool_bin = |a: bool, b: bool, op: BinOp| {
        NdArrayValue::from_vec_bool(vec![a])
            .binary(&NdArrayValue::from_vec_bool(vec![b]), op)
            .unwrap()
    };
    assert_eq!(
        bool_bin(true, false, BinOp::Multiply).storage(),
        &NdArrayStorage::Bool(vec![false])
    );
    assert_eq!(
        bool_bin(true, false, BinOp::LogicalOr).storage(),
        &NdArrayStorage::Bool(vec![true])
    );
    assert_eq!(
        bool_bin(true, false, BinOp::BitwiseXor).storage(),
        &NdArrayStorage::Bool(vec![true])
    );
}

#[test]
fn float_and_complex_binary_cover_nan_and_complex_ordering() {
    let f32_bin = |a: f32, b: f32, op: BinOp| {
        NdArrayValue::from_vec_f32(vec![a])
            .binary(&NdArrayValue::from_vec_f32(vec![b]), op)
            .unwrap()
    };
    for maximum in [
        f32_bin(f32::NAN, 1.0, BinOp::Maximum),
        f32_bin(1.0, f32::NAN, BinOp::Minimum),
    ] {
        match maximum.storage() {
            NdArrayStorage::F32(values) => assert!(values[0].is_nan()),
            other => panic!("unexpected storage {:?}", other.dtype()),
        }
    }
    assert_eq!(f32_bin(1.0, 2.0, BinOp::Maximum).storage(), &NdArrayStorage::F32(vec![2.0]));
    // The host layer computes real true-division in float64 regardless of the input width.
    let f32_division = f32_bin(1.0, 0.0, BinOp::TrueDivide);
    assert_eq!(f32_division.dtype(), DType::Float64);
    assert_eq!(f64_values(&f32_division), vec![f64::INFINITY]);
    assert_eq!(f64_values(&f32_bin(1.0, 4.0, BinOp::TrueDivide)), vec![0.25]);

    let f64_bin = |a: f64, b: f64, op: BinOp| {
        NdArrayValue::from_vec_f64(vec![a])
            .binary(&NdArrayValue::from_vec_f64(vec![b]), op)
            .unwrap()
    };
    assert_eq!(f64_values(&f64_bin(-7.5, 2.0, BinOp::FloorDivide)), vec![-4.0]);
    assert_eq!(f64_values(&f64_bin(-7.5, 2.0, BinOp::Remainder)), vec![0.5]);
    assert_eq!(f64_values(&f64_bin(7.5, -2.0, BinOp::Remainder)), vec![-0.5]);
    assert!(f64_values(&f64_bin(5.0, 0.0, BinOp::Remainder))[0].is_nan());

    let divided = NdArrayValue::from_vec_i32(vec![7])
        .binary(&NdArrayValue::from_vec_i32(vec![2]), BinOp::TrueDivide)
        .unwrap();
    assert_eq!(divided.dtype(), DType::Float64);
    assert_eq!(f64_values(&divided), vec![3.5]);

    let c64 = NdArrayValue::from_vec_c64(vec![Complex32::new(1.0, 2.0), Complex32::new(1.0, 2.0)]);
    let other = NdArrayValue::from_vec_c64(vec![Complex32::new(1.0, 1.0), Complex32::new(2.0, 0.0)]);
    let maximum = c64.binary(&other, BinOp::Maximum).unwrap();
    assert_eq!(
        maximum.storage(),
        &NdArrayStorage::C64(vec![Complex32::new(1.0, 2.0), Complex32::new(2.0, 0.0)])
    );
    let minimum = c64.binary(&other, BinOp::Minimum).unwrap();
    assert_eq!(
        minimum.storage(),
        &NdArrayStorage::C64(vec![Complex32::new(1.0, 1.0), Complex32::new(1.0, 2.0)])
    );

    let product = NdArrayValue::from_vec_c128(vec![Complex64::new(1.0, 1.0)])
        .binary(
            &NdArrayValue::from_vec_c128(vec![Complex64::new(1.0, -1.0)]),
            BinOp::Multiply,
        )
        .unwrap();
    assert_eq!(
        product.storage(),
        &NdArrayStorage::C128(vec![Complex64::new(2.0, 0.0)])
    );
    let quotient = NdArrayValue::from_vec_c128(vec![Complex64::new(1.0, 1.0)])
        .binary(
            &NdArrayValue::from_vec_c128(vec![Complex64::new(1.0, -1.0)]),
            BinOp::TrueDivide,
        )
        .unwrap();
    assert_eq!(quotient.dtype(), DType::Complex128);
    assert_eq!(
        quotient.storage(),
        &NdArrayStorage::C128(vec![Complex64::new(0.0, 1.0)])
    );
}

#[test]
fn reductions_cover_accumulator_dtypes_nan_and_multiple_axes() {
    assert_eq!(
        NdArrayValue::from_vec_i8(vec![-128, 127])
            .sum(None, false)
            .unwrap()
            .storage(),
        &NdArrayStorage::I64(vec![-1])
    );
    assert_eq!(
        NdArrayValue::from_vec_i8(vec![100, 2])
            .prod(None, false)
            .unwrap()
            .storage(),
        &NdArrayStorage::I64(vec![200])
    );
    assert_eq!(
        NdArrayValue::from_vec_u8(vec![16, 16])
            .prod(None, false)
            .unwrap()
            .storage(),
        &NdArrayStorage::U64(vec![256])
    );
    assert_eq!(
        NdArrayValue::from_vec_u64(vec![u64::MAX - 1, 2])
            .sum(None, false)
            .unwrap()
            .storage(),
        &NdArrayStorage::U64(vec![0])
    );

    let cube = NdArrayValue::from_vec_i32((1..=8).collect())
        .reshape(&[2, 2, 2])
        .unwrap();
    let collapsed = cube.sum(Some(&[0, 2]), false).unwrap();
    assert_eq!(collapsed.shape(), &[2]);
    assert_eq!(collapsed.storage(), &NdArrayStorage::I64(vec![14, 22]));
    let kept = cube.sum(Some(&[0, 2]), true).unwrap();
    assert_eq!(kept.shape(), &[1, 2, 1]);
    assert_eq!(kept.storage(), &NdArrayStorage::I64(vec![14, 22]));
    assert_eq!(cube.sum(Some(&[-3, -1]), false).unwrap(), collapsed);
    assert_eq!(cube.sum(Some(&[2, 0, 2]), false).unwrap(), collapsed);

    let rows = NdArrayValue::from_vec_f64(vec![1.0, f64::NAN, 3.0, 4.0])
        .reshape(&[2, 2])
        .unwrap();
    let row_max = rows.max(Some(&[1]), false).unwrap();
    assert_eq!(row_max.shape(), &[2]);
    assert!(f64_values(&row_max)[0].is_nan());
    assert_eq!(f64_values(&row_max)[1], 4.0);
    let row_min = rows.min(Some(&[-1]), true).unwrap();
    assert_eq!(row_min.shape(), &[2, 1]);
    assert!(f64_values(&row_min)[0].is_nan());
    assert_eq!(f64_values(&row_min)[1], 3.0);

    let empty = NdArrayValue::zeros(vec![0, 2], DType::Float64).unwrap();
    let empty_mean = empty.mean(Some(&[0]), false).unwrap();
    assert_eq!(empty_mean.shape(), &[2]);
    assert!(f64_values(&empty_mean).iter().all(|value| value.is_nan()));
    assert!(
        empty
            .max(Some(&[0]), false)
            .unwrap_err()
            .to_string()
            .contains("zero-size array")
    );

    let c64 = NdArrayValue::from_vec_c64(vec![Complex32::new(1.0, 1.0), Complex32::new(3.0, -1.0)]);
    let c64_mean = c64.mean(None, false).unwrap();
    assert_eq!(c64_mean.dtype(), DType::Complex64);
    assert_eq!(
        c64_mean.storage(),
        &NdArrayStorage::C64(vec![Complex32::new(2.0, 0.0)])
    );
    let c128 = NdArrayValue::from_vec_c128(vec![Complex64::new(2.0, 2.0), Complex64::new(4.0, 0.0)]);
    let c128_mean = c128.mean(None, false).unwrap();
    assert_eq!(c128_mean.dtype(), DType::Complex128);
    assert_eq!(
        c128_mean.storage(),
        &NdArrayStorage::C128(vec![Complex64::new(3.0, 1.0)])
    );
}

#[test]
fn unary_semantics_cover_signed_unsigned_and_complex_dtypes() {
    let i8_unary = |value: i8, op: UnOp| NdArrayValue::from_vec_i8(vec![value]).unary(op).unwrap();
    assert_eq!(i8_unary(-128, UnOp::Negative).storage(), &NdArrayStorage::I8(vec![-128]));
    assert_eq!(i8_unary(-128, UnOp::Abs).storage(), &NdArrayStorage::I8(vec![-128]));
    assert_eq!(i8_unary(-5, UnOp::Sign).storage(), &NdArrayStorage::I8(vec![-1]));
    assert_eq!(i8_unary(0, UnOp::Sign).storage(), &NdArrayStorage::I8(vec![0]));
    assert_eq!(i8_unary(0, UnOp::BitwiseNot).storage(), &NdArrayStorage::I8(vec![-1]));

    assert_eq!(
        NdArrayValue::from_vec_i16(vec![i16::MIN])
            .unary(UnOp::Negative)
            .unwrap()
            .storage(),
        &NdArrayStorage::I16(vec![i16::MIN])
    );
    assert_eq!(
        NdArrayValue::from_vec_i32(vec![i32::MIN])
            .unary(UnOp::Negative)
            .unwrap()
            .storage(),
        &NdArrayStorage::I32(vec![i32::MIN])
    );
    assert_eq!(
        NdArrayValue::from_vec_i64(vec![i64::MIN])
            .unary(UnOp::Abs)
            .unwrap()
            .storage(),
        &NdArrayStorage::I64(vec![i64::MIN])
    );

    let u8_unary = |value: u8, op: UnOp| NdArrayValue::from_vec_u8(vec![value]).unary(op).unwrap();
    assert_eq!(u8_unary(1, UnOp::Negative).storage(), &NdArrayStorage::U8(vec![255]));
    assert_eq!(u8_unary(0, UnOp::BitwiseNot).storage(), &NdArrayStorage::U8(vec![255]));
    assert_eq!(u8_unary(0, UnOp::Sign).storage(), &NdArrayStorage::U8(vec![0]));
    assert_eq!(u8_unary(7, UnOp::Sign).storage(), &NdArrayStorage::U8(vec![1]));
    assert_eq!(
        NdArrayValue::from_vec_u16(vec![2])
            .unary(UnOp::Negative)
            .unwrap()
            .storage(),
        &NdArrayStorage::U16(vec![65534])
    );
    assert_eq!(
        NdArrayValue::from_vec_u32(vec![65_536])
            .unary(UnOp::Square)
            .unwrap()
            .storage(),
        &NdArrayStorage::U32(vec![0])
    );
    assert_eq!(
        NdArrayValue::from_vec_u64(vec![0])
            .unary(UnOp::BitwiseNot)
            .unwrap()
            .storage(),
        &NdArrayStorage::U64(vec![u64::MAX])
    );

    assert_eq!(
        NdArrayValue::from_vec_f32(vec![-2.0])
            .unary(UnOp::Sign)
            .unwrap()
            .storage(),
        &NdArrayStorage::F32(vec![-1.0])
    );
    assert_eq!(
        NdArrayValue::from_vec_f32(vec![4.0])
            .unary(UnOp::Reciprocal)
            .unwrap()
            .storage(),
        &NdArrayStorage::F32(vec![0.25])
    );
    assert_eq!(
        NdArrayValue::from_vec_f32(vec![-1.5])
            .unary(UnOp::Floor)
            .unwrap()
            .storage(),
        &NdArrayStorage::F32(vec![-2.0])
    );
    let reciprocal_zero = NdArrayValue::from_vec_f64(vec![-0.0])
        .unary(UnOp::Reciprocal)
        .unwrap();
    assert_eq!(f64_values(&reciprocal_zero), vec![f64::NEG_INFINITY]);
    let is_nan = NdArrayValue::from_vec_f64(vec![f64::NAN, 1.0])
        .unary(UnOp::IsNan)
        .unwrap();
    assert_eq!(is_nan.storage(), &NdArrayStorage::Bool(vec![true, false]));

    assert_eq!(
        NdArrayValue::from_vec_c64(vec![Complex32::new(1.0, 2.0)])
            .unary(UnOp::Conjugate)
            .unwrap()
            .storage(),
        &NdArrayStorage::C64(vec![Complex32::new(1.0, -2.0)])
    );
    assert_eq!(
        NdArrayValue::from_vec_c64(vec![Complex32::new(3.0, 4.0)])
            .unary(UnOp::Sign)
            .unwrap()
            .storage(),
        &NdArrayStorage::C64(vec![Complex32::new(0.6, 0.8)])
    );
    let c128_abs = NdArrayValue::from_vec_c128(vec![Complex64::new(5.0, 12.0)])
        .unary(UnOp::Abs)
        .unwrap();
    assert_eq!(c128_abs.dtype(), DType::Float64);
    assert_eq!(c128_abs.storage(), &NdArrayStorage::F64(vec![13.0]));
    assert_eq!(
        NdArrayValue::from_vec_c128(vec![Complex64::new(0.0, 0.0)])
            .unary(UnOp::Sign)
            .unwrap()
            .storage(),
        &NdArrayStorage::C128(vec![Complex64::new(0.0, 0.0)])
    );

    assert_eq!(
        NdArrayValue::from_vec_bool(vec![true])
            .unary(UnOp::Abs)
            .unwrap()
            .storage(),
        &NdArrayStorage::Bool(vec![true])
    );
    assert_eq!(
        NdArrayValue::from_vec_bool(vec![true, false])
            .unary(UnOp::LogicalNot)
            .unwrap()
            .storage(),
        &NdArrayStorage::Bool(vec![false, true])
    );
    assert!(
        NdArrayValue::from_vec_bool(vec![true])
            .unary(UnOp::Negative)
            .unwrap_err()
            .to_string()
            .contains("numpy boolean negative")
    );
}

#[test]
fn pad_and_dynamic_update_slice_cover_batched_shapes_and_errors() {
    let batched = NdArrayValue::from_vec_i32(vec![1, 2, 3, 4])
        .reshape(&[2, 1, 2])
        .unwrap();
    let padded = batched
        .pad(&[(1, 0), (0, 1), (0, 1)], &NdArrayScalar::I64(0))
        .unwrap();
    assert_eq!(padded.shape(), &[3, 2, 3]);
    assert_eq!(
        padded.storage(),
        &NdArrayStorage::I32(vec![
            0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 3, 4, 0, 0, 0, 0,
        ])
    );

    // The constant fill is cast to the array dtype before it is written.
    let narrow = NdArrayValue::ones(vec![1], DType::Int8)
        .unwrap()
        .pad(&[(1, 1)], &NdArrayScalar::I64(300))
        .unwrap();
    assert_eq!(narrow.storage(), &NdArrayStorage::I8(vec![44, 1, 44]));

    let base = NdArrayValue::zeros(vec![2, 2, 2], DType::Float64).unwrap();
    let update = NdArrayValue::from_vec_f64(vec![1.0, 2.0])
        .reshape(&[2, 1, 1])
        .unwrap();
    let updated = base.dynamic_update_slice(&update, &[0, 1, 1]).unwrap();
    assert_eq!(updated.shape(), &[2, 2, 2]);
    assert_eq!(
        f64_values(&updated),
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0]
    );

    assert!(
        batched
            .pad(&[(1, 0), (0, 1)], &NdArrayScalar::I64(0))
            .unwrap_err()
            .to_string()
            .contains("pad widths must match")
    );
    assert!(
        base.dynamic_update_slice(&NdArrayValue::zeros(vec![2, 2], DType::Float64).unwrap(), &[0, 0])
            .unwrap_err()
            .to_string()
            .contains("matching rank")
    );
    assert!(
        base.dynamic_update_slice(&NdArrayValue::zeros(vec![2, 2, 2], DType::Float64).unwrap(), &[1, 0, 0])
            .unwrap_err()
            .to_string()
            .contains("out of bounds")
    );
}
