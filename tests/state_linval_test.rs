//! Tests for `AbstractLinVal`, `Uninitialized` and the ref-aval registry
//! (`jax/_src/state/types.py`).

use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrValue, MemorySpace, ShapedArray, SourceErrorClass,
    abstract_token,
};
use jax::_src::dtypes::DType;
use jax::_src::state::types::{
    AbstractLinVal, TransformedRefAvalError, Uninitialized, get_ref_aval_from_value,
    register_ref_type_aval_mapping, uninitialized,
};

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn shaped(shape: &[i64], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, false))
}

#[test]
fn linval_delegates_metadata_to_the_inner_aval() {
    let inner = shaped(&[2, 3], DType::Float32);
    let linval = AbstractLinVal::new(inner.clone(), Some(MemorySpace::Host));
    assert_eq!(linval.shape().unwrap(), dims(&[2, 3]));
    assert_eq!(linval.dtype().unwrap(), DType::Float32);
    assert_eq!(linval.ndim().unwrap(), 2);
    assert_eq!(linval.memory_space(), Some(MemorySpace::Host));
    assert!(linval.inner_aval().ptr_eq(&inner));
    assert_eq!(
        linval.repr(),
        "AbstractLinVal(inner_aval=ShapedArray(float32[2,3]), memory_space=MemorySpace.Host)"
    );
    assert_eq!(
        AbstractValue::str_short(&linval, false, false).unwrap(),
        linval.repr()
    );
    assert_eq!(AbstractValue::weak_type(&linval), Some(false));

    let token = AbstractLinVal::new(abstract_token(), None);
    let error = token.shape().unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::AttributeError);
    assert!(error.message().ends_with("has no `shape`."));
}

#[test]
fn linval_equality_and_hash_use_inner_identity_and_memory_space() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let inner = shaped(&[2], DType::Float32);
    let left = AbstractLinVal::new(inner.clone(), None);
    let same = AbstractLinVal::new(inner.clone(), None);
    let other_handle = AbstractLinVal::new(shaped(&[2], DType::Float32), None);
    let other_space = AbstractLinVal::new(inner, Some(MemorySpace::Host));
    assert_eq!(left, same);
    assert_ne!(left, other_handle);
    assert_ne!(left, other_space);

    let hash_of = |value: &AbstractLinVal| {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    };
    assert_eq!(hash_of(&left), hash_of(&same));
}

#[test]
fn uninitialized_and_aval_error_are_sentinels() {
    let value = uninitialized();
    assert!(
        (&*value as &dyn std::any::Any)
            .downcast_ref::<Uninitialized>()
            .is_some()
    );

    let error = TransformedRefAvalError::new("TransformedRefs cannot be abstractified.");
    assert_eq!(error.message(), "TransformedRefs cannot be abstractified.");
    assert_eq!(
        error.to_string(),
        "TransformedRefs cannot be abstractified."
    );
}

#[test]
fn ref_aval_registry_defaults_and_overrides() {
    let inner = shaped(&[4], DType::Float32);
    let value = Arc::new(inner) as CoreIrValue;
    let (ref_aval, returned) = get_ref_aval_from_value(&value).unwrap();
    assert_eq!(ref_aval.to_string(), "Ref{float32[4]}");
    assert!(Arc::ptr_eq(&returned, &value));

    #[derive(Clone, Debug)]
    struct CustomRefValue;
    register_ref_type_aval_mapping::<CustomRefValue>(Arc::new(|value: &CoreIrValue| {
        let inner =
            AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(7)], DType::Int32, false));
        let ref_aval =
            jax::_src::state::types::AbstractRef::new(inner, Some(MemorySpace::Host), None)
                .unwrap();
        Ok((ref_aval, Arc::clone(value)))
    }));
    let custom = Arc::new(CustomRefValue) as CoreIrValue;
    let (ref_aval, _) = get_ref_aval_from_value(&custom).unwrap();
    assert_eq!(ref_aval.to_string(), "Ref<MemorySpace.Host>{int32[7]}");
}
