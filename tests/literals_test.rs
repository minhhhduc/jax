use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{AbstractValue, CoreIrValue};
use jax::_src::dtypes::DType;
use jax::_src::literals::{
    TypedComplex, TypedFloat, TypedInt, TypedScalar, is_typed_scalar, typed_scalar_types,
};

#[test]
fn typed_scalars_carry_weak_avals() {
    let int = TypedInt::new(BigInt::from(3), DType::Int8);
    assert_eq!(int.aval().str_short(true, false).unwrap(), "i8[]");
    assert!(int.aval().weak_type());
    assert_eq!(int.aval().dtype(), DType::Int8);

    let float = TypedFloat::new(1.5, DType::Float32);
    assert_eq!(float.aval().str_short(true, false).unwrap(), "f32[]");
    assert!(float.aval().weak_type());

    let complex = TypedComplex::new(1.0, 2.0, DType::Complex64);
    assert_eq!(complex.aval().str_short(true, false).unwrap(), "c64[]");
    assert!(complex.aval().weak_type());
}

#[test]
fn typed_scalars_render_like_the_source_classes() {
    assert_eq!(
        TypedInt::new(BigInt::from(7), DType::Int32).repr(),
        "TypedInt(7, dtype=int32)"
    );
    assert_eq!(
        TypedFloat::new(1.0, DType::Float32).repr(),
        "TypedFloat(1.0, dtype=float32)"
    );
    assert_eq!(TypedFloat::new(1.0, DType::Float32).to_string(), "1.0");
    assert_eq!(TypedFloat::new(1.5, DType::Float64).to_string(), "1.5");
    assert_eq!(TypedFloat::new(-0.0, DType::Float32).to_string(), "-0.0");

    assert_eq!(
        TypedComplex::new(1.0, 2.0, DType::Complex64).repr(),
        "TypedComplex((1+2j), dtype=complex64)"
    );
    assert_eq!(
        TypedComplex::new(0.0, 1.0, DType::Complex64).to_string(),
        "1j"
    );
    assert_eq!(
        TypedComplex::new(1.5, -2.5, DType::Complex128).to_string(),
        "(1.5-2.5j)"
    );
    assert_eq!(
        TypedComplex::new(1.0, 0.0, DType::Complex64).to_string(),
        "(1+0j)"
    );
}

#[test]
fn typed_scalar_enum_and_registry_helpers() {
    let scalar = TypedScalar::Float(TypedFloat::new(2.0, DType::Float64));
    assert_eq!(scalar.dtype(), DType::Float64);
    assert_eq!(scalar.aval().str_short(true, false).unwrap(), "f64[]");
    assert_eq!(scalar.repr(), "TypedFloat(2.0, dtype=float64)");

    let types = typed_scalar_types();
    assert_eq!(types.len(), 3);
    assert_ne!(types[0], types[1]);
    assert_ne!(types[1], types[2]);

    let value: CoreIrValue = Arc::new(TypedInt::new(BigInt::from(1), DType::Int32));
    assert!(is_typed_scalar(&value));
    let plain: CoreIrValue = Arc::new(1_i64);
    assert!(!is_typed_scalar(&plain));
    assert!(value.downcast_ref::<TypedInt>().is_some());
}
