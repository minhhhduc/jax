//! Tests for `ShapeDtypeStruct` in `src/_src/core.rs` (`jax/_src/core.py`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{CoreIrValue, MemorySpace, ShapeDtypeStruct, SourceErrorClass};
use jax::_src::dtypes::{DType, DynDType};

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn new(shape: &[i64]) -> ShapeDtypeStruct {
    ShapeDtypeStruct::new(
        dims(shape),
        Some(DynDType::Builtin(DType::Float32)),
        None,
        false,
        None,
        false,
        None,
        None,
    )
    .unwrap()
}

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn metadata_and_rendering_match_the_source() {
    let struct_value = new(&[2, 3]);
    assert_eq!(struct_value.ndim(), 2);
    assert_eq!(struct_value.size(), BigInt::from(6));
    assert_eq!(struct_value.len().unwrap(), BigInt::from(2));
    assert!(!struct_value.is_empty());
    assert_eq!(struct_value.dtype(), &DynDType::Builtin(DType::Float32));
    assert_eq!(
        struct_value.repr(),
        "ShapeDtypeStruct(shape=(2, 3), dtype=float32)"
    );
    assert_eq!(struct_value.to_string(), struct_value.repr());

    let scalar = new(&[]);
    let error = scalar.len().unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::TypeError);
    assert_eq!(error.message(), "len() of unsized object");

    let full = ShapeDtypeStruct::new(
        dims(&[4]),
        Some(DynDType::Builtin(DType::Int32)),
        Some(Arc::new(1_u8) as CoreIrValue),
        true,
        Some(Arc::new(2_u8) as CoreIrValue),
        true,
        Some(MemorySpace::Host),
        Some(Arc::new(3_u8) as CoreIrValue),
    )
    .unwrap();
    assert!(full.weak_type());
    assert!(full.is_ref());
    assert_eq!(full.memory_space(), Some(MemorySpace::Host));
    assert!(full.sharding().is_some());
    assert!(full.layout().is_some());
    assert!(full.manual_axis_type().is_some());
    assert_eq!(
        full.repr(),
        "ShapeDtypeStruct(shape=(4,), dtype=int32, sharding=<provider>, format=<provider>, \
         weak_type=True, manual_axis_type=<provider>, is_ref=True)"
    );
}

#[test]
fn dtype_is_required_and_handles_participate_in_equality() {
    let error =
        ShapeDtypeStruct::new(dims(&[2]), None, None, false, None, false, None, None).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(
        error.message(),
        "ShapeDtypeStruct: dtype must be specified."
    );

    let left = new(&[2]);
    let same = new(&[2]);
    let other_dtype = ShapeDtypeStruct::new(
        dims(&[2]),
        Some(DynDType::Builtin(DType::Float64)),
        None,
        false,
        None,
        false,
        None,
        None,
    )
    .unwrap();
    let with_sharding = ShapeDtypeStruct::new(
        dims(&[2]),
        Some(DynDType::Builtin(DType::Float32)),
        Some(Arc::new(1_u8) as CoreIrValue),
        false,
        None,
        false,
        None,
        None,
    )
    .unwrap();
    assert_eq!(left, same);
    assert_eq!(hash_of(&left), hash_of(&same));
    assert_ne!(left, other_dtype);
    assert_ne!(left, with_sharding);

    // Extended dtypes render their own name.
    let extended = ShapeDtypeStruct::new(
        dims(&[1]),
        Some(DynDType::Extended(jax::_src::dtypes::ExtendedDType::new(
            "custom8",
            DType::Uint8,
            DType::Float32,
            true,
        ))),
        None,
        false,
        None,
        false,
        None,
        None,
    )
    .unwrap();
    assert!(extended.repr().contains("dtype=custom8"));
}

#[test]
fn format_and_like_report_provider_boundaries() {
    let struct_value = new(&[2]);
    assert!(matches!(
        struct_value.format_error(),
        jax::_src::core::CoreIrError::UnsupportedProvider {
            operation: "jax.sharding.Format"
        }
    ));
    assert!(matches!(
        struct_value.like_error(),
        jax::_src::core::CoreIrError::UnsupportedProvider {
            operation: "shaped_abstractify"
        }
    ));
}
