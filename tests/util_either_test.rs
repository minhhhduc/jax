use std::hash::{Hash, Hasher};
use std::sync::Arc;

use jax::_src::util::{Either, either_left, either_right};

#[test]
fn constructors_and_properties_preserve_the_frozen_value_shape() {
    let left = Either::left(7_i32);
    assert!(left.is_left());
    assert!(!left.is_right());
    assert_eq!(left.val(), &7);
    assert_eq!(*left.from_left().unwrap(), 7);
    assert_eq!(left.repr(), "Left(7)");
    assert_eq!(format!("{left:?}"), "Left(7)");

    let right = Either::new(true, "value".to_owned());
    assert!(right.is_right());
    assert!(!right.is_left());
    assert_eq!(right.val(), "value");
    assert_eq!(right.from_right().unwrap(), "value");
    assert_eq!(right.repr(), "Right(value)");
}

#[test]
fn wrong_side_access_is_a_blank_assertion_error() {
    let left = Either::left(Arc::new(11_i32));
    let error = left.from_right().unwrap_err();
    assert_eq!(
        error.class,
        jax::_src::core::SourceErrorClass::AssertionError
    );
    assert_eq!(error.to_string(), "");

    let right = Either::right(Arc::new(13_i32));
    let error = right.from_left().unwrap_err();
    assert_eq!(
        error.class,
        jax::_src::core::SourceErrorClass::AssertionError
    );
    assert_eq!(error.to_string(), "");
}

#[test]
fn accessors_clone_handles_without_cloning_the_underlying_value() {
    let value = Arc::new(vec![1_i32, 2, 3]);
    let either = Either::left(Arc::clone(&value));
    let extracted = either.from_left().unwrap();
    assert!(Arc::ptr_eq(extracted, &value));
    assert!(Arc::ptr_eq(either.val(), &value));
}

struct CloneTrap;

impl Clone for CloneTrap {
    fn clone(&self) -> Self {
        panic!("Either accessor must not clone its payload");
    }
}

#[test]
fn accessors_borrow_payloads_without_a_clone_bound() {
    let either = Either::left(CloneTrap);
    let borrowed = either.from_left().unwrap();
    assert!(std::ptr::eq(borrowed, either.val()));
}

#[test]
fn equality_and_hash_follow_the_immutable_field_tuple() {
    let left = Either::left(3_i32);
    let same = Either::new(false, 3_i32);
    let right = Either::right(3_i32);
    assert_eq!(left, same);
    assert_ne!(left, right);

    let mut left_hasher = std::collections::hash_map::DefaultHasher::new();
    let mut same_hasher = std::collections::hash_map::DefaultHasher::new();
    left.hash(&mut left_hasher);
    same.hash(&mut same_hasher);
    assert_eq!(left_hasher.finish(), same_hasher.finish());
}

#[test]
fn function_and_bang_forms_share_the_constructor_core_and_evaluate_once() {
    let function_left = either_left(17_i32);
    let function_right = either_right(19_i32);
    assert_eq!(function_left.repr(), "Left(17)");
    assert_eq!(function_right.repr(), "Right(19)");

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let value_calls = Arc::clone(&calls);
    let macro_left = jax::either_left!({
        value_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        23_i32
    });
    assert_eq!(*macro_left.from_left().unwrap(), 23);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let source_macro_right = jax::macros::_src::util::either_right!(29_i32);
    assert_eq!(*source_macro_right.from_right().unwrap(), 29);
}
