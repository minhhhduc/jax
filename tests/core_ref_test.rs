//! Tests for the `Ref` value family in `src/_src/core.rs`.

use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, ArrayRefImpl, CoreIrError, CoreIrValue, InternalMutableArrayEffect,
    MemorySpace, PrimitiveRef, Ref, RefRefs, ShapedArray, SourceErrorClass, accum_grad_in_ref,
    accum_grad_in_ref_p, empty_ref_abstract_eval, empty_ref_p, free_ref_abstract_eval, free_ref_p,
    freeze_abstract_eval, freeze_p, internal_mutable_array_effect, is_ref_like, ref_abstract_eval,
    ref_p, register_internal_mutable_array_effect, register_ref_aval_mapping, typeof_value,
};
use jax::_src::dtypes::DType;
use jax::_src::state::types::AbstractRef;

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn shaped(shape: &[i64], dtype: DType, weak_type: bool) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, weak_type))
}

fn ref_aval(shape: &[i64], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(AbstractRef::new(shaped(shape, dtype, false), None, None).unwrap())
}

fn low_ref(buffer: CoreIrValue) -> Ref {
    let aval = ref_aval(&[2], DType::Int32);
    let array_ref = ArrayRefImpl::new(aval.clone(), buffer).unwrap();
    Ref::new(aval, RefRefs::Low(array_ref)).unwrap()
}

#[test]
fn ref_values_expose_aval_metadata_and_render_buffers() {
    let buffer = Arc::new("Array([1, 2], dtype=int32)".to_owned()) as CoreIrValue;
    let reference = low_ref(buffer);
    assert!(is_ref_like(
        &(Arc::new(reference.clone()) as CoreIrValue),
        reference.aval()
    ));
    assert!(reference.committed());
    assert_eq!(reference.repr(), "Ref([1, 2], dtype=int32)");
    assert_eq!(reference.shape().unwrap(), dims(&[2]));
    assert_eq!(reference.dtype().unwrap(), DType::Int32);
    assert_eq!(reference.ndim().unwrap(), 1);
    assert_eq!(reference.size().unwrap(), BigInt::from(2));
    assert_eq!(reference.len().unwrap(), BigInt::from(2));

    // High refs pair a high aval with provider-owned refs and print `Ref(refs)`.
    #[derive(Debug)]
    struct HighAval;
    impl jax::_src::core::AbstractValue for HighAval {
        fn is_high(&self) -> bool {
            true
        }
        fn source_repr(&self) -> Result<String, jax::_src::core::SourceError> {
            Ok("HighAval".to_owned())
        }
    }
    let high_ref_aval = AbstractValueRef::new(
        AbstractRef::new(AbstractValueRef::new(HighAval), None, None).unwrap(),
    );
    let high = Ref::new(
        high_ref_aval,
        RefRefs::High(Arc::new("hi".to_owned()) as CoreIrValue),
    )
    .unwrap();
    assert!(high.aval().is_high());
    assert_eq!(high.repr(), "Ref(hi)");

    let error = Ref::new(
        shaped(&[2], DType::Int32, false),
        RefRefs::High(Arc::new(1_i64) as CoreIrValue),
    )
    .unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::AssertionError);
    assert_eq!(error.message(), "Ref requires an AbstractRef aval");

    let array_error = ArrayRefImpl::new(
        shaped(&[2], DType::Int32, false),
        Arc::new(1_i64) as CoreIrValue,
    )
    .unwrap_err();
    assert_eq!(
        array_error.message(),
        "ArrayRefImpl requires a Ref aval with a shaped inner aval"
    );

    assert!(matches!(
        reference.getitem(None),
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_get"
        })
    ));
    assert!(matches!(
        reference.format_error(),
        CoreIrError::UnsupportedProvider { .. }
    ));
    assert!(matches!(
        reference.unsafe_buffer_pointer(),
        CoreIrError::UnsupportedProvider { .. }
    ));
}

#[test]
fn ref_aval_mapping_abstractifies_ref_values() {
    register_ref_aval_mapping();
    let reference = low_ref(Arc::new("buf".to_owned()) as CoreIrValue);
    let value = Arc::new(reference.clone()) as CoreIrValue;
    let aval = typeof_value(&value).unwrap();
    assert_eq!(aval.str_short(false, false).unwrap(), "Ref{int32[2]}");
}

#[test]
fn ref_abstract_eval_adopts_and_hides_memory_space() {
    register_internal_mutable_array_effect();
    let host_inner = AbstractValueRef::new(ShapedArray::new_with(
        dims(&[3]),
        DType::Float32,
        true,
        None,
        None,
        MemorySpace::Host,
        None,
    ));
    let (aval, effects) = ref_abstract_eval(&host_inner, None, None, false).unwrap();
    assert_eq!(
        aval.str_short(false, false).unwrap(),
        "Ref<MemorySpace.Host>{float32[3]}"
    );
    assert_eq!(effects.len(), 1);
    assert!(effects[0].is_instance_of::<InternalMutableArrayEffect>());
    assert!(jax::_src::effects::control_flow_allowed_effects.contains(&effects[0].clone()));

    let device_inner = shaped(&[2], DType::Int32, true);
    let (aval, effects) = ref_abstract_eval(&device_inner, None, None, true).unwrap();
    assert_eq!(aval.str_short(false, false).unwrap(), "Ref{int32[2]}");
    assert_eq!(effects.len(), 1);
    assert!(internal_mutable_array_effect().is_instance_of::<InternalMutableArrayEffect>());

    let (empty_aval, _) = empty_ref_abstract_eval(&device_inner, None).unwrap();
    assert_eq!(empty_aval.str_short(false, false).unwrap(), "Ref{int32[2]}");
    let error = empty_ref_abstract_eval(&shaped(&[2], DType::Int32, false), None)
        .and_then(|_| freeze_abstract_eval(&shaped(&[2], DType::Int32, false)).map(|_| ()))
        .unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::TypeError);

    let (frozen, effects) = freeze_abstract_eval(&ref_aval(&[2], DType::Int32)).unwrap();
    assert_eq!(frozen.str_short(false, false).unwrap(), "int32[2]");
    assert_eq!(effects.len(), 1);
    assert!(free_ref_abstract_eval().is_empty());
}

#[test]
fn ref_primitives_carry_source_flags() {
    let primitives: [&PrimitiveRef; 5] = [
        ref_p(),
        empty_ref_p(),
        free_ref_p(),
        freeze_p(),
        accum_grad_in_ref_p(),
    ];
    let names: Vec<String> = primitives
        .iter()
        .map(|primitive| primitive.name().unwrap())
        .collect();
    assert_eq!(
        names,
        vec![
            "new_ref",
            "empty_ref",
            "free_ref",
            "freeze",
            "accum_grad_in_ref"
        ]
    );
    assert!(ref_p().ref_primitive());
    assert!(ref_p().ref_allocating());
    assert!(empty_ref_p().ref_primitive());
    assert!(free_ref_p().multiple_results());
    assert!(freeze_p().ref_primitive());
    let value = Arc::new(7_i64) as CoreIrValue;
    assert!(Arc::ptr_eq(&accum_grad_in_ref(Arc::clone(&value)), &value));
}

#[test]
fn named_axis_effect_value_eq_and_hash() {
    use jax::_src::core::NamedAxisEffect;
    use jax::_src::effects::IntoEffectValue;

    let a1 = NamedAxisEffect::new("batch").into_effect_value();
    let a2 = NamedAxisEffect::new("batch").into_effect_value();
    let b = NamedAxisEffect::new("seq").into_effect_value();
    assert_eq!(a1, a2);
    assert_ne!(a1, b);
    assert_eq!(NamedAxisEffect::new("batch").to_string(), "NamedAxisEffect(name=\"batch\")");
}
