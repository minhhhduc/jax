use std::sync::atomic::{AtomicUsize, Ordering};

extern crate jax as rust_jax;

use jax::_src::core::SourceErrorClass;
use jax::_src::linear_util::{EqualStore, Store};
use jax::_src::util::{_original_func, PropertyCallable, PropertyDescriptor, PropertyKind};

static GETTER_CALLS: AtomicUsize = AtomicUsize::new(0);

struct Borrowed<'a> {
    value: &'a str,
}

impl<'a> Borrowed<'a> {
    #[allow(clippy::needless_lifetimes)]
    #[jax::_src::linear_util::property]
    pub fn value<'b>(&'b self) -> &'b str {
        GETTER_CALLS.fetch_add(1, Ordering::SeqCst);
        self.value
    }
}

struct Generic<T> {
    value: T,
}

struct WhereGetter<T> {
    value: T,
}

impl<T> WhereGetter<T> {
    #[inline]
    #[jax::_src::linear_util::property]
    pub fn borrowed<'a>(&'a self) -> &'a T
    where
        T: 'a,
    {
        &self.value
    }

    #[jax::_src::linear_util::property]
    pub fn static_borrow(&self) -> &T
    where
        T: 'static,
    {
        &self.value
    }
}

impl<T> Generic<T> {
    #[jax::_src::linear_util::property]
    pub fn value(&self) -> &T {
        &self.value
    }
}

struct SameNameA;

impl SameNameA {
    #[jax::_src::linear_util::property]
    fn value(&self) -> usize {
        1
    }
}

struct SameNameB;

impl SameNameB {
    #[jax::_src::linear_util::property]
    fn value(&self) -> usize {
        2
    }
}

#[test]
fn descriptor_retains_original_borrowed_getter_without_early_call() {
    GETTER_CALLS.store(0, Ordering::SeqCst);
    let owner = Borrowed { value: "borrowed" };
    let descriptor = Borrowed::__jax_property_value();
    assert_eq!(descriptor.kind(), PropertyKind::ReadOnly);
    assert_eq!(descriptor.identity().name(), "value");
    assert_eq!(GETTER_CALLS.load(Ordering::SeqCst), 0);

    let getter = _original_func(descriptor.as_callable()).expect("getter");
    assert_eq!(GETTER_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(getter(&owner), "borrowed");
    assert_eq!(GETTER_CALLS.load(Ordering::SeqCst), 1);
}

#[test]
fn generic_monomorphizations_share_declaration_identity() {
    let i32_descriptor = Generic::<i32>::__jax_property_value();
    let string_descriptor = Generic::<String>::__jax_property_value();
    assert_eq!(
        i32_descriptor.identity(),
        string_descriptor.identity(),
        "one generic declaration has one semantic getter identity"
    );
    let generic = Generic { value: 7_i32 };
    assert_eq!(generic.value, 7);
}

#[test]
fn method_lifetime_and_where_bounds_are_retained_by_descriptor_constructor() {
    let owner = WhereGetter {
        value: String::from("where-bound"),
    };
    let borrowed = WhereGetter::<String>::__jax_property_borrowed();
    let borrowed_getter = _original_func(borrowed.as_callable()).expect("borrowed getter");
    assert_eq!(borrowed_getter(&owner), "where-bound");

    let static_borrow = WhereGetter::<String>::__jax_property_static_borrow();
    let static_getter = _original_func(static_borrow.as_callable()).expect("static getter");
    assert_eq!(static_getter(&owner), "where-bound");
}

#[test]
fn same_named_getters_at_distinct_spans_are_distinct() {
    assert_ne!(
        SameNameA::__jax_property_value().identity(),
        SameNameB::__jax_property_value().identity()
    );
}

#[test]
fn descriptor_equality_and_hash_use_declaration_identity() {
    let getter: fn(&SameNameA) -> usize = SameNameA::value;
    let left = PropertyDescriptor::<SameNameA, _>::from_optional_getter(
        "property_descriptor_test:identity",
        "value",
        Some(getter),
    );
    let right = PropertyDescriptor::<SameNameA, _>::from_optional_getter(
        "property_descriptor_test:identity",
        "value",
        None::<fn(&SameNameA) -> usize>,
    );
    assert_eq!(left, right);
}

#[test]
fn missing_property_getter_fails_only_when_unwrapped() {
    type Getter = fn(&SameNameA) -> usize;
    let descriptor = PropertyDescriptor::<SameNameA, Getter>::from_optional_getter(
        "property_descriptor_test:missing",
        "value",
        None,
    );
    let callable = descriptor.as_callable();
    let error = _original_func(callable).expect_err("missing getter must fail");
    assert_eq!(error.class, SourceErrorClass::AssertionError);
    assert!(error.message.is_empty());
}

#[test]
fn store_getters_are_annotated_without_changing_their_methods() {
    let store_descriptor = Store::<usize>::__jax_property_val();
    let equal_descriptor = EqualStore::<usize>::__jax_property_val();
    assert_eq!(store_descriptor.kind(), PropertyKind::ReadOnly);
    assert_eq!(equal_descriptor.kind(), PropertyKind::ReadOnly);
    assert_eq!(store_descriptor.identity().name(), "val");
    assert_eq!(equal_descriptor.identity().name(), "val");

    let store: Store<usize> = Store::new();
    assert_eq!(
        store.val().expect_err("empty store").to_string(),
        "Store empty"
    );
}

#[test]
fn cached_callable_metadata_unwraps_without_claiming_caching() {
    let getter: fn(&SameNameA) -> usize = SameNameA::value;
    let callable = PropertyCallable::CachedProperty { func: &getter };
    let original = _original_func(callable).expect("cached getter");
    assert_eq!(original(&SameNameA), 1);

    let descriptor = PropertyDescriptor::<SameNameA, fn(&SameNameA) -> usize>::cached(
        "property_descriptor_test:cached",
        "value",
        getter,
    );
    assert_eq!(descriptor.kind(), PropertyKind::Cached);
    assert_eq!(descriptor.getter().expect("typed getter")(&SameNameA), 1);
}

#[test]
fn original_function_bang_form_uses_the_same_unwrap_core() {
    let getter: fn(&SameNameB) -> usize = SameNameB::value;
    let original = jax::macros::_src::util::_original_func!(PropertyCallable::Function(&getter))
        .expect("ordinary getter");
    assert_eq!(original(&SameNameB), 2);
}
