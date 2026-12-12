use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::linear_util::{Store, StoreException, merge_linear_aux};

#[derive(Debug)]
struct MarkerError;

impl fmt::Display for MarkerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("marker")
    }
}

impl Error for MarkerError {}

#[derive(Debug)]
struct WrappedStoreException(StoreException);

impl fmt::Display for WrappedStoreException {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl Error for WrappedStoreException {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.0)
    }
}

#[test]
fn neither_and_both_use_exact_store_exception_messages() {
    let first = Store::<i32>::new();
    let second = Store::<i32>::new();
    let neither = merge_linear_aux(|| first.val(), || second.val()).unwrap_err();
    let neither = neither.downcast_ref::<StoreException>().unwrap();
    assert_eq!(neither.to_string(), "neither store occupied");
    assert!(neither.suppresses_context());
    assert_eq!(
        neither
            .handler_context()
            .unwrap()
            .implicit_error()
            .unwrap()
            .to_string(),
        "Store empty"
    );

    first.store(1).unwrap();
    second.store(2).unwrap();
    let both = merge_linear_aux(|| first.val(), || second.val()).unwrap_err();
    assert_eq!(
        both.downcast_ref::<StoreException>().unwrap().to_string(),
        "both stores occupied"
    );
}

#[test]
fn exactly_one_returns_bool_and_same_arc_value() {
    let first = Store::new();
    let second = Store::new();
    first.store(String::from("first")).unwrap();
    let expected = first.val().unwrap();
    let (from_first, value) = merge_linear_aux(|| first.val(), || second.val()).unwrap();
    assert!(from_first);
    assert!(Arc::ptr_eq(&expected, &value));

    second.store(String::from("second")).unwrap();
    first.reset();
    let expected = second.val().unwrap();
    let (from_first, value) =
        jax::macros::_src::linear_util::merge_linear_aux!(|| first.val(), || second.val(),)
            .unwrap();
    assert!(!from_first);
    assert!(Arc::ptr_eq(&expected, &value));
}

#[test]
fn first_non_store_error_propagates_without_calling_second() {
    let second_calls = Arc::new(Mutex::new(0_u8));
    let observed = Arc::clone(&second_calls);
    let error = SourceError::with_cause(
        SourceErrorClass::ProviderError,
        "first provider failed",
        MarkerError,
    );
    let result = merge_linear_aux(
        || Err::<Arc<i32>, _>(error),
        move || {
            *observed.lock().unwrap() += 1;
            Ok::<Arc<i32>, StoreException>(Arc::new(2_i32))
        },
    );
    let error = result.unwrap_err();
    assert_eq!(*second_calls.lock().unwrap(), 0);
    let source = error.downcast_ref::<SourceError>().unwrap();
    assert_eq!(source.class, SourceErrorClass::ProviderError);
    assert_eq!(source.message, "first provider failed");
    assert_eq!(source.cause().unwrap().to_string(), "marker");
}

#[test]
fn second_non_store_error_propagates_after_first_store_error() {
    let second_calls = Arc::new(Mutex::new(0_u8));
    let observed = Arc::clone(&second_calls);
    let first = Store::<i32>::new();
    let second_error = SourceError::new(SourceErrorClass::ProviderError, "second failed");
    let result = merge_linear_aux(
        || first.val(),
        move || {
            *observed.lock().unwrap() += 1;
            Err::<Arc<i32>, _>(second_error)
        },
    );
    let error = result.unwrap_err();
    assert_eq!(*second_calls.lock().unwrap(), 1);
    assert_eq!(
        error.downcast_ref::<SourceError>().unwrap().to_string(),
        "second failed"
    );
}

#[test]
fn wrapper_with_store_exception_cause_propagates_without_calling_second() {
    let first = Store::<i32>::new();
    let wrapped = WrappedStoreException(first.val().unwrap_err());
    let second_calls = Arc::new(Mutex::new(0_u8));
    let observed = Arc::clone(&second_calls);
    let error = merge_linear_aux(
        || Err::<Arc<i32>, _>(wrapped),
        move || {
            *observed.lock().unwrap() += 1;
            Ok::<Arc<i32>, StoreException>(Arc::new(7_i32))
        },
    )
    .unwrap_err();
    assert_eq!(*second_calls.lock().unwrap(), 0);
    let wrapped = error.downcast_ref::<WrappedStoreException>().unwrap();
    assert_eq!(wrapped.to_string(), "Store empty");
    assert_eq!(wrapped.source().unwrap().to_string(), "Store empty");
}

#[test]
fn wrapper_with_store_exception_cause_from_second_propagates() {
    let first = Store::<i32>::new();
    let second = Store::<i32>::new();
    let wrapped = WrappedStoreException(second.val().unwrap_err());
    let second_calls = Arc::new(Mutex::new(0_u8));
    let observed = Arc::clone(&second_calls);
    let error = merge_linear_aux(
        || first.val(),
        move || {
            *observed.lock().unwrap() += 1;
            Err::<Arc<i32>, _>(wrapped)
        },
    )
    .unwrap_err();
    assert_eq!(*second_calls.lock().unwrap(), 1);
    assert!(error.downcast_ref::<WrappedStoreException>().is_some());
}
