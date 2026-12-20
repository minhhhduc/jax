use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValue, CoreIrValue, SourceErrorClass, definitely_equal, definitely_equal_one_of_dim,
    definitely_equal_shape, dilate_dim, dim_constant, dim_value_aval, dim_value_dtype,
    divide_shape_sizes, is_constant_shape, is_empty_shape, stride_dim,
};
use jax::_src::dtypes::{DType, DtypeConfig};

fn dim(value: i64) -> CoreIrValue {
    Arc::new(BigInt::from(value))
}

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

#[test]
fn definitely_equal_uses_identity_and_scalar_values() {
    let shared: CoreIrValue = Arc::new(3_i64);
    assert!(definitely_equal(&shared, &shared));
    assert!(definitely_equal(&dim(3), &dim(3)));
    assert!(!definitely_equal(&dim(3), &dim(4)));

    let a: CoreIrValue = Arc::new(7_usize);
    let b: CoreIrValue = Arc::new(7_usize);
    assert!(definitely_equal(&a, &b));
    let opaque_a: CoreIrValue = Arc::new("text".to_owned());
    let opaque_b: CoreIrValue = Arc::new("text".to_owned());
    assert!(!definitely_equal(&opaque_a, &opaque_b));
}

#[test]
fn shape_equality_and_emptiness_follow_the_source() {
    let s1 = vec![dim(2), dim(3)];
    let s2 = vec![dim(2), dim(3)];
    let s3 = vec![dim(2), dim(4)];
    assert!(definitely_equal_shape(&s1, &s2));
    assert!(!definitely_equal_shape(&s1, &s3));
    assert!(!definitely_equal_shape(&s1, &[dim(2)]));

    assert!(definitely_equal_one_of_dim(&dim(3), &s1));
    assert!(!definitely_equal_one_of_dim(&dim(5), &s1));

    assert!(is_constant_shape(&s1));
    let opaque: CoreIrValue = Arc::new("x".to_owned());
    assert!(!is_constant_shape(&[opaque]));

    assert!(is_empty_shape(&[dim(2), dim(0)]));
    assert!(!is_empty_shape(&s1));
}

#[test]
fn integer_dimension_scalars_match_across_rust_types() {
    let signed: CoreIrValue = Arc::new(-3_i8);
    let wide: CoreIrValue = Arc::new(BigInt::from(-3_i128));
    let boolean: CoreIrValue = Arc::new(true);
    let one: CoreIrValue = Arc::new(1_u32);

    assert!(definitely_equal(&signed, &wide));
    assert!(definitely_equal(&boolean, &one));
    assert!(is_constant_shape(&[signed, boolean]));
    assert!(is_empty_shape(&[Arc::new(0_u16) as CoreIrValue]));
}

#[test]
fn divide_shape_sizes_reports_remainders_and_zero_sizes() {
    assert_eq!(
        divide_shape_sizes(&dims(&[6]), &dims(&[2, 3])).unwrap(),
        BigInt::from(1)
    );
    // Equal sizes, including the all-zero case, return 1.
    assert_eq!(
        divide_shape_sizes(&dims(&[0]), &dims(&[0])).unwrap(),
        BigInt::from(1)
    );
    assert_eq!(
        divide_shape_sizes(&dims(&[12]), &dims(&[2, 3])).unwrap(),
        BigInt::from(2)
    );

    let error = divide_shape_sizes(&dims(&[7]), &dims(&[2])).unwrap_err();
    assert_eq!(
        error.class(),
        SourceErrorClass::InconclusiveDimensionOperation
    );
    assert_eq!(
        error.message(),
        "Cannot divide evenly the sizes of shapes (7) and (2). The remainder 1 should be 0."
    );

    // A zero numerator divides evenly by any non-zero size.
    assert_eq!(
        divide_shape_sizes(&dims(&[0]), &dims(&[2])).unwrap(),
        BigInt::from(0)
    );

    // A zero divisor with a non-zero numerator is Python's division by zero.
    let zero = divide_shape_sizes(&dims(&[1]), &dims(&[0])).unwrap_err();
    assert_eq!(zero.class(), SourceErrorClass::ZeroDivisionError);
    assert_eq!(zero.message(), "integer division or modulo by zero");
}

#[test]
fn dilate_and_stride_dim_clamp_at_zero() {
    assert_eq!(
        dilate_dim(&BigInt::from(3), &BigInt::from(1)),
        BigInt::from(3)
    );
    assert_eq!(
        dilate_dim(&BigInt::from(3), &BigInt::from(2)),
        BigInt::from(5)
    );
    assert_eq!(
        dilate_dim(&BigInt::from(0), &BigInt::from(2)),
        BigInt::from(0)
    );

    assert_eq!(
        stride_dim(&BigInt::from(10), &BigInt::from(3), &BigInt::from(2)),
        BigInt::from(4)
    );
    // d < window_size floors a negative quotient and clamps to zero.
    assert_eq!(
        stride_dim(&BigInt::from(2), &BigInt::from(3), &BigInt::from(2)),
        BigInt::from(0)
    );
    assert_eq!(
        stride_dim(&BigInt::from(3), &BigInt::from(3), &BigInt::from(1)),
        BigInt::from(1)
    );
}

#[test]
fn dimension_values_follow_the_int_dtype_config() {
    let config = DtypeConfig::default();
    assert_eq!(dim_value_dtype(&config), DType::Int32);
    let aval = dim_value_aval(&config);
    assert_eq!(aval.dtype(), DType::Int32);
    assert!(aval.weak_type());
    assert_eq!(aval.str_short(true, false).unwrap(), "i32[]");
    let constant = dim_constant(&BigInt::from(4), &config);
    assert_eq!(*constant.downcast_ref::<i32>().unwrap(), 4);

    let x64 = DtypeConfig {
        enable_x64: true,
        ..DtypeConfig::default()
    };
    assert_eq!(dim_value_dtype(&x64), DType::Int64);
    let constant = dim_constant(&BigInt::from(4), &x64);
    assert_eq!(*constant.downcast_ref::<i64>().unwrap(), 4);
}
