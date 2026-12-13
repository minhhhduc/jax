use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{
    CoreIrValue, JaxprParams, Primitive, SourceErrorClass, TraceTag, TraceTagValue,
    primitive_to_lojax,
};

fn tag_hash(tag: &TraceTag) -> u64 {
    let mut hasher = DefaultHasher::new();
    tag.hash(&mut hasher);
    hasher.finish()
}

fn params() -> JaxprParams {
    Arc::new(RwLock::new(IndexMap::new()))
}

#[test]
fn trace_tags_have_stable_identity_hash_and_weak_lifetime() {
    let first = TraceTag::new();
    let alias = first.clone();
    let second = jax::macros::_src::core::trace_tag!();
    assert!(first.same_identity(&alias));
    assert_eq!(first, alias);
    assert!(!first.same_identity(&second));
    assert_eq!(first, second);
    assert_eq!(tag_hash(&first), tag_hash(&alias));
    assert_eq!(tag_hash(&first), tag_hash(&second));

    let weak = first.weak();
    assert!(weak.upgrade().is_some_and(|value| value == alias));
    drop(first);
    assert!(weak.upgrade().is_some());
    drop(alias);
    assert!(weak.upgrade().is_none());
}

#[test]
fn trace_tag_can_be_carried_by_existing_unconstrained_metadata_value() {
    let tag = TraceTag::new();
    let metadata: TraceTagValue = Arc::new(tag.clone());
    let recovered = metadata.downcast_ref::<TraceTag>().unwrap();
    assert!(recovered.same_identity(&tag));
}

#[test]
fn to_lojax_uses_live_name_exact_error_and_ignores_high_flag() {
    let primitive = Primitive::new("lowering");
    primitive.set_multiple_results(true);
    primitive.set_name("renamed-lowering");
    let args: Vec<CoreIrValue> = vec![Arc::new("opaque")];
    let params = params();
    let error = primitive.to_lojax(&args, &params).unwrap_err();
    assert_eq!(
        error.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    assert_eq!(
        error.to_string(),
        "Primitive 'renamed-lowering' has is_high=True but no to_lojax lowering rule."
    );
}

#[test]
fn to_lojax_function_and_macro_forms_evaluate_arguments_once() {
    let primitive = Primitive::new("once");
    let args = vec![Arc::new("opaque") as CoreIrValue];
    let params = params();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let args_calls = Arc::clone(&calls);
    let params_calls = Arc::clone(&calls);
    let function_error = primitive_to_lojax(
        &primitive,
        {
            args_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            &args
        },
        {
            params_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            &params
        },
    )
    .unwrap_err();
    assert_eq!(
        function_error.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);

    let macro_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let macro_args_calls = Arc::clone(&macro_calls);
    let macro_params_calls = Arc::clone(&macro_calls);
    let macro_error = jax::macros::_src::core::primitive_to_lojax!(
        &primitive,
        {
            macro_args_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            &args
        },
        {
            macro_params_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            &params
        },
    )
    .unwrap_err();
    assert_eq!(
        macro_error.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    assert_eq!(macro_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
}
