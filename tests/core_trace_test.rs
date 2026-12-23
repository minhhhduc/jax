use std::cell::Cell;
use std::sync::{Arc, Weak};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::core::{TraceBase, TraceOwner, TraceRef, TraceTagValue};
use jax::{trace_new, trace_weak};

enum TagResult {
    Missing,
    Value(TraceTagValue),
    AttributeError,
    RuntimeError,
}

struct BaseOwner {
    base: TraceBase<Self>,
    name: &'static str,
    type_repr: &'static str,
    tag: TagResult,
}

impl BaseOwner {
    fn new(weak: Weak<Self>, name: &'static str, type_repr: &'static str, tag: TagResult) -> Self {
        Self {
            base: TraceBase::new(weak),
            name,
            type_repr,
            tag,
        }
    }
}

impl TraceOwner for BaseOwner {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        self.name
    }

    fn source_type_repr(&self) -> String {
        self.type_repr.to_owned()
    }

    fn trace_main_tag(&self) -> Result<Option<TraceTagValue>, SourceError> {
        match &self.tag {
            TagResult::Missing => Ok(None),
            TagResult::Value(value) => Ok(Some(value.clone())),
            TagResult::AttributeError => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "tag unavailable",
            )),
            TagResult::RuntimeError => Err(SourceError::with_cause(
                SourceErrorClass::RuntimeError,
                "tag provider failed",
                std::io::Error::other("provider cause"),
            )),
        }
    }
}

struct DerivedOwner {
    base: TraceBase<Self>,
}

impl DerivedOwner {
    fn new(weak: Weak<Self>) -> Self {
        Self {
            base: TraceBase::new(weak),
        }
    }
}

impl TraceOwner for DerivedOwner {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        "DerivedTrace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'tests.DerivedTrace'>".to_owned()
    }

    fn invalidate(&self) {
        // This models source DynamicJaxprTrace's cleanup override, which does
        // not call Trace.invalidate().
    }
}

fn base_builder(calls: &Cell<usize>) -> impl FnOnce(Weak<BaseOwner>) -> BaseOwner + '_ {
    move |weak| {
        calls.set(calls.get() + 1);
        BaseOwner::new(
            weak,
            "BaseTrace",
            "<class 'tests.BaseTrace'>",
            TagResult::Missing,
        )
    }
}

#[test]
fn concrete_owner_weak_identity_and_expiry_use_one_allocation() {
    let trace: TraceRef<BaseOwner> = trace_new!(|weak: Weak<BaseOwner>| {
        BaseOwner::new(
            weak,
            "BaseTrace",
            "<class 'tests.BaseTrace'>",
            TagResult::Missing,
        )
    });
    let alias = trace.clone();
    let weak = trace_weak!(&trace);

    assert!(trace.same_identity(&alias));
    assert!(weak.same_identity(&trace.weak()));
    assert!(
        weak.upgrade()
            .is_some_and(|upgraded| { upgraded.same_identity(&trace) })
    );

    drop(trace);
    assert!(weak.upgrade().is_some());
    drop(alias);
    assert!(weak.upgrade().is_none());
}

#[test]
fn fresh_owner_and_clone_identity_are_distinct_and_shared() {
    let first: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "same-name",
            "<class 'tests.BaseTrace'>",
            TagResult::Missing,
        )
    });
    let second: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "same-name",
            "<class 'tests.BaseTrace'>",
            TagResult::Missing,
        )
    });
    let alias = first.clone();

    assert!(!first.same_identity(&second));
    assert!(first.same_identity(&alias));
    assert!(first.is_valid());
    assert!(first.requires_low());
    alias.set_requires_low(false);
    assert!(!first.requires_low());
    first.invalidate();
    assert!(!alias.is_valid());
}

#[test]
fn derived_owner_weak_points_to_derived_identity_and_override_is_preserved() {
    let trace: TraceRef<DerivedOwner> = TraceRef::new_cyclic(DerivedOwner::new);
    let weak = trace.weak();

    assert!(
        weak.upgrade()
            .is_some_and(|upgraded| { upgraded.same_identity(&trace) })
    );
    assert!(trace.is_valid());
    trace.set_requires_low(false);
    assert!(!trace.requires_low());
    trace.invalidate();
    assert!(trace.is_valid());
}

#[test]
fn source_repr_defaults_and_exact_default_errors_are_typed() {
    let trace: TraceRef<DerivedOwner> = TraceRef::new_cyclic(DerivedOwner::new);

    assert_eq!(trace.repr(), "DerivedTrace");
    assert_eq!(format!("{trace:?}"), "DerivedTrace");
    assert_eq!(format!("{trace}"), "DerivedTrace");

    let stage = trace.stage_value_error();
    assert_eq!(stage.class, SourceErrorClass::NotImplementedError);
    assert_eq!(stage.message, "must override");
    let primitive = trace.process_primitive_error();
    assert_eq!(primitive.class, SourceErrorClass::NotImplementedError);
    assert_eq!(primitive.message, "must override");

    let custom_jvp = trace.process_custom_jvp_call_error();
    assert_eq!(custom_jvp.class, SourceErrorClass::NotImplementedError);
    assert_eq!(
        custom_jvp.message,
        "<class 'tests.DerivedTrace'> must override process_custom_jvp_call ".to_owned()
            + "to handle custom_jvp primitives"
    );
    let custom_vjp = trace.process_custom_vjp_call_error();
    assert_eq!(custom_vjp.class, SourceErrorClass::NotImplementedError);
    assert_eq!(
        custom_vjp.message,
        "<class 'tests.DerivedTrace'> must override process_custom_vjp_call ".to_owned()
            + "to handle custom_vjp primitives"
    );
}

#[test]
fn full_raise_preserves_input_identity_without_dispatch() {
    let trace: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "BaseTrace",
            "<class 'tests.BaseTrace'>",
            TagResult::Missing,
        )
    });
    let value = Arc::new(String::from("identity"));
    let raised = trace.full_raise(value.clone());
    assert!(Arc::ptr_eq(&value, &raised));
}

#[test]
fn main_preserves_false_and_zero_identity_and_suppresses_only_attribute_error() {
    let false_value = Arc::new(false) as TraceTagValue;
    let false_trace: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "FalseTagTrace",
            "<class 'tests.FalseTagTrace'>",
            TagResult::Value(false_value.clone()),
        )
    });
    let returned_false = false_trace.main().unwrap().unwrap();
    assert!(Arc::ptr_eq(&returned_false, &false_value));
    assert!(!returned_false.downcast_ref::<bool>().copied().unwrap());

    let zero_value = Arc::new(0_i64) as TraceTagValue;
    let zero_trace: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "ZeroTagTrace",
            "<class 'tests.ZeroTagTrace'>",
            TagResult::Value(zero_value.clone()),
        )
    });
    let returned_zero = zero_trace.main().unwrap().unwrap();
    assert!(Arc::ptr_eq(&returned_zero, &zero_value));
    assert_eq!(*returned_zero.downcast_ref::<i64>().unwrap(), 0);

    let missing: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "MissingTagTrace",
            "<class 'tests.MissingTagTrace'>",
            TagResult::Missing,
        )
    });
    assert!(missing.main().unwrap().is_none());

    let attribute_error: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "AttributeErrorTrace",
            "<class 'tests.AttributeErrorTrace'>",
            TagResult::AttributeError,
        )
    });
    assert!(attribute_error.main().unwrap().is_none());

    let provider_error: TraceRef<BaseOwner> = TraceRef::new_cyclic(|weak| {
        BaseOwner::new(
            weak,
            "ProviderErrorTrace",
            "<class 'tests.ProviderErrorTrace'>",
            TagResult::RuntimeError,
        )
    });
    let error = provider_error.main().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.message, "tag provider failed");
    assert!(error.cause().is_some());
}

#[test]
fn function_and_macro_constructors_share_core_and_evaluate_builder_once() {
    let calls = Cell::new(0_usize);
    let trace: TraceRef<BaseOwner> = jax::macros::_src::core::trace_new!(base_builder(&calls));
    assert_eq!(calls.get(), 1);
    assert_eq!(trace.source_name(), "BaseTrace");

    let second_calls = Cell::new(0_usize);
    let second: TraceRef<BaseOwner> = trace_new!(base_builder(&second_calls));
    assert_eq!(second_calls.get(), 1);
    let weak = jax::macros::_src::core::trace_weak!(&second);
    assert!(
        weak.upgrade()
            .is_some_and(|upgraded| { upgraded.same_identity(&second) })
    );
}
