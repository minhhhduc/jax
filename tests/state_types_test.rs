//! Tests for `src/_src/state/types.rs` (`AbstractRef` avals).

use std::any::Any;
use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, MemorySpace, ShapedArray,
    SourceErrorClass, abstract_token, typematch,
};
use jax::_src::dtypes::DType;
use jax::_src::state::types::{AbstractRef, shaped_array_ref};

fn shaped(shape: &[i64], dtype: DType, weak_type: bool) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|d| BigInt::from(*d)).collect(),
        dtype,
        weak_type,
    ))
}

fn reference(inner: AbstractValueRef) -> AbstractRef {
    AbstractRef::new(inner, None, None).unwrap()
}

#[test]
fn ref_renders_inner_aval_and_memory_space() {
    let plain = shaped_array_ref(
        vec![BigInt::from(2), BigInt::from(3)],
        DType::Float32,
        false,
    )
    .unwrap();
    assert_eq!(plain.to_string(), "Ref{float32[2,3]}");
    assert_eq!(
        plain.shape().unwrap(),
        vec![BigInt::from(2), BigInt::from(3)]
    );
    assert_eq!(plain.dtype().unwrap(), DType::Float32);
    assert_eq!(plain.ndim().unwrap(), 2);
    assert_eq!(plain.size().unwrap(), BigInt::from(6));
    assert_eq!(plain.len().unwrap(), BigInt::from(2));

    let host = AbstractRef::new(
        shaped(&[2], DType::Float32, false),
        Some(MemorySpace::Host),
        None,
    )
    .unwrap();
    assert_eq!(host.to_string(), "Ref<MemorySpace.Host>{float32[2]}");
    // The inner aval's memory space is hidden as Device.
    assert_eq!(
        host.inner_aval().comparison().unwrap().memory_space,
        MemorySpace::Device
    );

    let unsized_ref = reference(shaped(&[], DType::Float32, false));
    let error = unsized_ref.len().unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::TypeError);
    assert_eq!(error.message(), "len() of unsized object");
}

#[test]
fn memory_space_validation_matches_the_source() {
    let host_inner = AbstractValueRef::new(ShapedArray::new_with(
        vec![BigInt::from(2)],
        DType::Float32,
        false,
        None,
        None,
        MemorySpace::Host,
        None,
    ));
    let error = AbstractRef::new(host_inner.clone(), None, None).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(
        error.message(),
        "Aval memory space MemorySpace.Host does not match the requested memory \
         space None."
    );

    let hidden = AbstractRef::new(host_inner, Some(MemorySpace::Host), None).unwrap();
    assert_eq!(
        hidden.inner_aval().comparison().unwrap().memory_space,
        MemorySpace::Device
    );
    assert_eq!(hidden.memory_space(), Some(MemorySpace::Host));
}

#[test]
fn refs_update_components_and_weak_types() {
    let ref_aval = reference(shaped(&[2], DType::Float32, false));
    let widened = ref_aval
        .update(Some(shaped(&[3], DType::Int32, false)), None, None)
        .unwrap();
    assert_eq!(widened.to_string(), "Ref{int32[3]}");

    let with_space = ref_aval.update(None, Some(MemorySpace::Any), None).unwrap();
    assert_eq!(with_space.to_string(), "Ref<MemorySpace.Any>{float32[2]}");

    let weak = reference(shaped(&[2], DType::Float32, true));
    assert!(weak.weak_type().unwrap());
    let strong = weak.update_weak_type(false).unwrap();
    assert!(!strong.weak_type().unwrap());
    assert_eq!(strong.to_string(), "Ref{float32[2]}");

    assert!(!ref_aval.weak_type().unwrap());
}

#[test]
fn tangent_and_ct_avals_wrap_the_inner_result() {
    let ints = reference(shaped(&[3], DType::Int32, false));
    let tangent = jax::_src::core::AbstractValue::to_tangent_aval(&ints).unwrap();
    assert_eq!(tangent.str_short(false, false).unwrap(), "Ref{float0[3]}");
    match jax::_src::core::AbstractValue::to_ct_aval(&ints) {
        Err(CoreIrError::UnsupportedProvider { operation }) => {
            assert_eq!(operation, "primal_sharding_to_cotangent_sharding")
        }
        other => panic!("unexpected result {other:?}"),
    }
}

#[test]
fn typematch_compares_inner_avals_and_memory_spaces() {
    let left = AbstractValueRef::new(reference(shaped(&[2], DType::Float32, true)));
    let same = AbstractValueRef::new(reference(shaped(&[2], DType::Float32, false)));
    let other_dtype = AbstractValueRef::new(reference(shaped(&[2], DType::Float64, false)));
    assert!(typematch(&left, &same, false));
    assert!(!typematch(&left, &other_dtype, false));

    let host = AbstractValueRef::new(
        AbstractRef::new(
            shaped(&[2], DType::Float32, false),
            Some(MemorySpace::Host),
            None,
        )
        .unwrap(),
    );
    let device = AbstractValueRef::new(
        AbstractRef::new(
            shaped(&[2], DType::Float32, false),
            Some(MemorySpace::Device),
            None,
        )
        .unwrap(),
    );
    let unspecified = AbstractValueRef::new(reference(shaped(&[2], DType::Float32, false)));
    assert!(!typematch(&host, &device, false));
    // A missing memory space is compatible with any space.
    assert!(typematch(&unspecified, &host, false));
}

#[test]
fn refs_over_provider_avals_raise_attribute_errors() {
    let ref_aval = reference(abstract_token());
    let error = ref_aval.shape().unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::AttributeError);
    assert!(error.message().ends_with("has no `shape`."));
    assert!(
        ref_aval
            .dtype()
            .unwrap_err()
            .message()
            .ends_with("has no `dtype`.")
    );
    assert!(
        ref_aval
            .sharding()
            .unwrap_err()
            .message()
            .ends_with("has no `sharding`.")
    );
}

#[test]
fn trait_update_parses_kwargs() {
    let ref_aval = reference(shaped(&[2], DType::Float32, false));
    let new_inner = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(4)],
        DType::Float32,
        false,
    ));
    let value = Arc::new(new_inner) as CoreIrValue;
    let updated = AbstractValue::update(&ref_aval, &[("inner_aval".to_owned(), value)]).unwrap();
    assert_eq!(updated.str_short(false, false).unwrap(), "Ref{float32[4]}");

    let space = Arc::new(MemorySpace::Host) as CoreIrValue;
    let updated = AbstractValue::update(&ref_aval, &[("memory_space".to_owned(), space)]).unwrap();
    assert_eq!(
        updated.str_short(false, false).unwrap(),
        "Ref<MemorySpace.Host>{float32[2]}"
    );

    let bad = Arc::new(7_i64) as CoreIrValue;
    assert!(AbstractValue::update(&ref_aval, &[("inner_aval".to_owned(), bad)]).is_err());

    // Rank mapping and high-ref values propagate the provider boundary.
    let spec: &dyn Any = &0usize;
    assert!(matches!(
        ref_aval.dec_rank(2, spec),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    let high = AbstractRef::new(shaped(&[2], DType::Float32, false), None, None).unwrap();
    assert!(matches!(
        AbstractValue::lower_val(&high, Arc::new(1_i64) as CoreIrValue),
        Ok(values) if values.len() == 1
    ));
}

#[test]
fn ref_effects_match_source_equality_and_registration() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use jax::_src::core::JaxprPpContext;
    use jax::_src::effects::{
        Effect, EffectValue, control_flow_allowed_effects, custom_derivatives_allowed_effects,
        partial_eval_kept_effects, remat_allowed_effects,
    };
    use jax::_src::pretty_printer::{OutputFormat, format_doc};
    use jax::_src::state::types::{AccumEffect, ReadEffect, RefEffect, StateEffect, WriteEffect};

    let read = ReadEffect::new(0);
    assert_eq!(read.to_string(), "Read<0>");
    assert_eq!(read.name(), "Read");
    assert_eq!(read.input(), 0);
    assert_eq!(read, ReadEffect::new(0));
    assert!(EffectValue::new(ReadEffect::new(0)) != EffectValue::new(WriteEffect::new(0)));

    let mut left = DefaultHasher::new();
    read.hash(&mut left);
    let mut right = DefaultHasher::new();
    ReadEffect::new(0).hash(&mut right);
    assert_eq!(left.finish(), right.finish());

    let read_value = EffectValue::new(ReadEffect::new(0));
    let write_value = EffectValue::new(WriteEffect::new(0));
    assert_ne!(read_value.source_hash(), write_value.source_hash());
    assert!(read_value.is_instance_of::<RefEffect>());
    assert!(read_value.is_instance_of::<ReadEffect>());
    assert!(!read_value.is_instance_of::<WriteEffect>());
    let accum_value = EffectValue::new(AccumEffect::new(1));
    assert!(accum_value.is_instance_of::<RefEffect>());

    assert!(control_flow_allowed_effects.contains(&read));
    assert!(custom_derivatives_allowed_effects.contains(&WriteEffect::new(0)));
    assert!(partial_eval_kept_effects.contains(&AccumEffect::new(0)));
    assert!(remat_allowed_effects.contains(&ReadEffect::new(0)));

    let atom_class = Effect::jaxpr_input_atom_effect(&read).unwrap();
    assert_eq!(atom_class.input(), &0);
    let replaced_value = atom_class.with_input_index(3).unwrap();
    assert_eq!(
        replaced_value
            .downcast_ref::<ReadEffect>()
            .expect("class preserved")
            .input(),
        3
    );
    // The trait object cannot offer the `Self: Sized` replacement method.
    use jax::_src::effects::JaxprInputEffectClass;
    assert_eq!(
        JaxprInputEffectClass::replace_input(&ReadEffect::new(0), 2).input(),
        2
    );

    let context = JaxprPpContext::new(None);
    let doc = read.pretty_print(&context);
    assert_eq!(
        format_doc(&doc, 80, false, OutputFormat::Text, false, "", None).trim(),
        "Read<0>"
    );

    let state_effect = StateEffect::Accum(AccumEffect::new(2));
    assert_eq!(state_effect.input(), 2);
    let erased = EffectValue::new(AccumEffect::new(state_effect.input()));
    assert!(erased.is_instance_of::<AccumEffect>());
}
