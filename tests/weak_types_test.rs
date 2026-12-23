//! Tests for weak-scalar registration and dtype/weak-type projection
//! (`jax/_src/dtypes.py`).

use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray};
use jax::_src::dtypes::{
    DType, dtype_and_weaktype, dtype_should_not_be_canonicalized, is_weakly_typed,
    is_weakly_typed_scalar, register_type_whose_dtype_should_not_be_canonicalized,
    register_weak_scalar_type,
};

fn shaped(weak_type: bool) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(2)],
        DType::Float32,
        weak_type,
    ))
}

#[test]
fn python_scalars_are_weak_and_bools_are_scalars() {
    let integer = Arc::new(3_i64) as CoreIrValue;
    assert!(is_weakly_typed(&integer));
    assert!(is_weakly_typed_scalar(&integer));

    let float = Arc::new(1.5_f64) as CoreIrValue;
    assert!(is_weakly_typed(&float));

    let boolean = Arc::new(true) as CoreIrValue;
    assert!(!is_weakly_typed(&boolean));
    assert!(is_weakly_typed_scalar(&boolean));

    let text = Arc::new("x".to_owned()) as CoreIrValue;
    assert!(!is_weakly_typed(&text));
    assert!(!is_weakly_typed_scalar(&text));
}

#[test]
fn registered_weak_scalar_types_extend_detection() {
    #[derive(Debug)]
    struct CustomScalar;
    let custom = Arc::new(CustomScalar) as CoreIrValue;
    assert!(!is_weakly_typed(&custom));
    register_weak_scalar_type::<CustomScalar>();
    assert!(is_weakly_typed(&custom));
    // Registration is process-global and additive.
    assert!(is_weakly_typed(&(Arc::new(1_i64) as CoreIrValue)));
}

#[test]
fn aval_weak_types_drive_scalar_and_dtype_projection() {
    let weak = Arc::new(shaped(true)) as CoreIrValue;
    assert!(is_weakly_typed(&weak));
    assert!(!is_weakly_typed_scalar(&weak)); // rank-1 weak aval is not a scalar
    let scalar_weak = Arc::new(AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        DType::Float32,
        true,
    ))) as CoreIrValue;
    assert!(is_weakly_typed_scalar(&scalar_weak));

    let strong = Arc::new(shaped(false)) as CoreIrValue;
    assert!(!is_weakly_typed(&strong));

    let (dtype, weak_flag) = dtype_and_weaktype(&weak).unwrap();
    assert_eq!(dtype, DType::Float32);
    assert!(weak_flag);
    let (dtype, weak_flag) = dtype_and_weaktype(&(Arc::new(7_i64) as CoreIrValue)).unwrap();
    assert_eq!(dtype, DType::Int32);
    assert!(weak_flag);
}

#[test]
fn non_canonicalized_type_registry_round_trips() {
    #[derive(Debug)]
    struct KeepDtype;
    let type_id = std::any::TypeId::of::<KeepDtype>();
    assert!(!dtype_should_not_be_canonicalized(type_id));
    register_type_whose_dtype_should_not_be_canonicalized::<KeepDtype>();
    assert!(dtype_should_not_be_canonicalized(type_id));
}
