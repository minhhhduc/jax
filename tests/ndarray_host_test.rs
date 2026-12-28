//! Tests for `src/_src/ndarray_host.rs` (approved reference/test substrate).

use num_complex::{Complex32, Complex64};

use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{
    BinOp, NdArrayValue, NdArrayValueError, NdArrayStorage, ReduceOp, UnOp, broadcast_shapes,
    numpy_result_type,
};

fn f64_values(array: &NdArrayValue) -> Vec<f64> {
    match array.storage() {
        NdArrayStorage::F64(values) => values.clone(),
        NdArrayStorage::F32(values) => values.iter().map(|v| f64::from(*v)).collect(),
        other => panic!("expected float storage, found {:?}", other.dtype()),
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
