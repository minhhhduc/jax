use std::sync::{Arc, Barrier, Mutex, OnceLock};
use std::thread;

use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::test_util::{
    collect_lowered_jaxprs, count_device_put, count_events, count_subjaxpr_to_hlo_conversion,
    initialize_event_listener,
};
use jax::_src::util::test_event_with_args;

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

fn value<T: Send + Sync + 'static>(value: T) -> CoreIrValue {
    Arc::new(value)
}

#[test]
fn event_listener_counts_nested_device_puts_and_aliases() {
    let _lock = test_lock();
    jax::macros::_src::test_util::initialize_event_listener!();
    let counter = count_device_put().enter();
    test_event_with_args("batched_device_put_start", []).unwrap();
    test_event_with_args("batched_device_put_start", []).unwrap();
    test_event_with_args("batched_device_put_end", []).unwrap();
    test_event_with_args("batched_device_put_end", []).unwrap();
    assert_eq!(counter.count().to_string(), "1");

    let generic = jax::macros::_src::test_util::count_events!("batched_device_put_start").enter();
    test_event_with_args("batched_device_put_start", []).unwrap();
    assert_eq!(generic.count().to_string(), "1");
}

#[test]
fn count_factory_baseline_is_captured_on_enter_and_is_thread_local() {
    let _lock = test_lock();
    initialize_event_listener();
    let factory = count_events("thread_event");
    test_event_with_args("thread_event", []).unwrap();
    let counter = factory.enter();
    test_event_with_args("thread_event", []).unwrap();
    assert_eq!(counter.count().to_string(), "1");

    let barrier = Arc::new(Barrier::new(2));
    let other_barrier = Arc::clone(&barrier);
    let other = thread::spawn(move || {
        initialize_event_listener();
        other_barrier.wait();
        test_event_with_args("thread_event", []).unwrap();
        counter.count()
    });
    barrier.wait();
    assert_eq!(other.join().unwrap().to_string(), "0");
}

#[test]
fn per_function_and_collection_contexts_preserve_aliases_and_restore() {
    let _lock = test_lock();
    initialize_event_listener();
    let lower = count_subjaxpr_to_hlo_conversion("fun").unwrap();
    let lower_handle = lower.handle();
    let function_name = value(String::from("my_fun"));
    test_event_with_args("lower_jaxpr_to_fun", [Arc::clone(&function_name)]).unwrap();
    assert_eq!(lower.count().unwrap().to_string(), "1");
    drop(lower);
    assert_eq!(lower_handle.count().unwrap().to_string(), "1");
    assert!(count_subjaxpr_to_hlo_conversion("fun").is_ok());

    let collection = collect_lowered_jaxprs().unwrap();
    let collection_handle = collection.handle();
    let first = value(1_u8);
    let second = value(2_u8);
    test_event_with_args(
        "mlir.collect_lowered_jaxprs",
        [Arc::clone(&first), Arc::clone(&second)],
    )
    .unwrap();
    let entries = collection.entries();
    assert_eq!(entries.len(), 1);
    assert!(Arc::ptr_eq(&entries[0][0], &first));
    assert!(Arc::ptr_eq(&entries[0][1], &second));
    drop(collection);
    assert_eq!(collection_handle.entries().len(), 1);
}

#[test]
fn per_function_errors_and_context_assertions_match_source() {
    let _lock = test_lock();
    initialize_event_listener();
    // A disabled per-function collector ignores malformed arguments.
    test_event_with_args("lower_jaxpr_to_fun", []).unwrap();

    let _lower = count_subjaxpr_to_hlo_conversion("fun").unwrap();
    let error = test_event_with_args("lower_jaxpr_to_fun", []).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.to_string(),
        "not enough values to unpack (expected 1, got 0)"
    );
    let error = test_event_with_args("lower_jaxpr_to_fun", [value(1_u8), value(2_u8)]).unwrap_err();
    assert_eq!(error.to_string(), "too many values to unpack (expected 1)");
    let error = test_event_with_args("lower_jaxpr_to_fun", [value(1_u8)]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::NotImplementedError);
    drop(_lower);

    let lower = count_subjaxpr_to_hlo_conversion("missing").unwrap();
    let error = lower.count().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.to_string(),
        "not enough values to unpack (expected at least 1, got 0)"
    );
    drop(lower);

    let lower = count_subjaxpr_to_hlo_conversion("fun").unwrap();
    let nested = count_subjaxpr_to_hlo_conversion("again").err().unwrap();
    assert_eq!(nested.class, SourceErrorClass::AssertionError);
    assert!(nested.to_string().is_empty());
    drop(lower);

    let lower = count_subjaxpr_to_hlo_conversion("fun").unwrap();
    test_event_with_args("lower_jaxpr_to_fun", [value(String::from("fun_a"))]).unwrap();
    test_event_with_args("lower_jaxpr_to_fun", [value(String::from("fun_b"))]).unwrap();
    let error = lower.count().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::Exception);
    assert_eq!(error.to_string(), "ambiguous name: fun");
}
