use std::sync::Arc;

use jax::_src::core::{
    AbstractFuture, AbstractToken, AbstractValue, AbstractValueRef, CoreIrValue, ShapedArray,
    abstract_token, get_token_aval,
};
use jax::_src::dtypes::DType;

#[test]
fn abstract_token_prints_like_the_source() {
    let token = abstract_token();
    assert_eq!(token.str_short(false, false).unwrap(), "Tok");
    assert_eq!(
        token
            .to_tangent_aval()
            .unwrap()
            .str_short(true, false)
            .unwrap(),
        "Tok"
    );
    assert_eq!(
        token.to_ct_aval().unwrap().str_short(true, false).unwrap(),
        "Tok"
    );
    // The singleton keeps identity across accesses.
    assert!(token.ptr_eq(&abstract_token()));
    assert!(matches!(
        token.concrete_type_id(),
        Some(id) if id == std::any::TypeId::of::<AbstractToken>()
    ));
}

#[test]
fn token_aval_matches_the_source_singleton() {
    let aval = get_token_aval();
    assert_eq!(aval.shape(), &[num_bigint::BigInt::from(0)]);
    assert_eq!(aval.dtype(), DType::Bool);
    assert!(!aval.weak_type());
    assert_eq!(aval.str_short(true, false).unwrap(), "bool[0]");
}

#[test]
fn abstract_future_renders_done_and_updates() {
    let inner: AbstractValueRef =
        AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Float32, false));
    let called = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&called);
    let future = AbstractFuture::new(
        inner.clone(),
        Arc::new(move |tracer: &CoreIrValue| {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Arc::clone(tracer))
        }),
    );
    assert_eq!(
        future.str_short(false, false).unwrap(),
        "AbstractFuture{f32[]}"
    );
    assert_eq!(future.inner_aval().str_short(true, false).unwrap(), "f32[]");

    let tracer: CoreIrValue = Arc::new(1_i64);
    assert!(Arc::ptr_eq(&future.done(&tracer).unwrap(), &tracer));
    assert_eq!(called.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Equality and hashing follow the inner aval.
    let same = AbstractFuture::new(
        AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Float32, false)),
        Arc::new(|tracer| Ok(Arc::clone(tracer))),
    );
    assert_eq!(future, same);
    let other = AbstractFuture::new(
        AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Int32, false)),
        Arc::new(|tracer| Ok(Arc::clone(tracer))),
    );
    assert_ne!(future, other);

    // `update` keeps unspecified fields.
    let updated = future.update(Some(other.inner_aval().clone()), None);
    assert_eq!(
        updated.inner_aval().str_short(true, false).unwrap(),
        "i32[]"
    );
    assert_eq!(
        updated.str_short(true, false).unwrap(),
        "AbstractFuture{i32[]}"
    );
    let kept = future.update(None, None);
    assert_eq!(kept, future);
}

#[test]
fn abstract_future_update_via_trait_kwargs() {
    let inner: AbstractValueRef =
        AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Float32, false));
    let future: AbstractValueRef = AbstractValueRef::new(AbstractFuture::new(
        inner,
        Arc::new(|tracer| Ok(Arc::clone(tracer))),
    ));
    let replacement = AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Float64, false));
    let updated = future
        .update(&[(
            "inner_aval".to_owned(),
            Arc::new(replacement) as CoreIrValue,
        )])
        .unwrap();
    assert_eq!(
        updated.str_short(false, false).unwrap(),
        "AbstractFuture{f64[]}"
    );

    let error = future
        .update(&[("unknown".to_owned(), Arc::new(1_i64) as CoreIrValue)])
        .unwrap_err();
    match error {
        jax::_src::core::CoreIrError::ValueError { message } => {
            assert!(message.contains("unexpected AbstractFuture update keyword"))
        }
        other => panic!("unexpected error {other:?}"),
    }
}
