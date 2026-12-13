use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use jax::_src::core::{CoreIrValue, SourceError, SourceErrorClass};
use jax::_src::util::{
    TestEventListener, get_test_event_listener, set_test_event_listener, test_event,
    test_event_with_args,
};

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

fn clear_listener() {
    jax::macros::_src::util::set_test_event_listener!(None);
}

fn value<T: Send + Sync + 'static>(value: T) -> CoreIrValue {
    Arc::new(value)
}

#[test]
fn no_listener_is_a_successful_noop() {
    let _lock = test_lock();
    clear_listener();
    assert!(test_event("no-listener").is_ok());
    assert!(get_test_event_listener().is_none());
}

#[test]
fn callback_receives_ordered_identity_handles_and_discards_success_value() {
    let _lock = test_lock();
    clear_listener();

    let seen = Arc::new(Mutex::new(None));
    let seen_callback = Arc::clone(&seen);
    let listener: TestEventListener = Arc::new(move |name, args| {
        assert_eq!(name, "ordered");
        assert_eq!(args.len(), 2);
        *seen_callback.lock().unwrap() = Some((name.to_owned(), args.to_vec()));
        Ok(value("discarded callback result"))
    });
    set_test_event_listener(Some(Arc::clone(&listener)));
    let first = value("first");
    let second = value(2_i32);

    assert!(test_event_with_args("ordered", [Arc::clone(&first), Arc::clone(&second)]).is_ok());
    let (name, args) = seen.lock().unwrap().clone().unwrap();
    assert_eq!(name, "ordered");
    assert!(Arc::ptr_eq(&args[0], &first));
    assert!(Arc::ptr_eq(&args[1], &second));
    assert!(get_test_event_listener().is_some_and(|current| Arc::ptr_eq(&current, &listener)));
    clear_listener();
}

#[test]
fn callback_errors_propagate_without_being_wrapped() {
    let _lock = test_lock();
    clear_listener();
    set_test_event_listener(Some(Arc::new(|_, _| {
        Err(SourceError::new(
            SourceErrorClass::ValueError,
            "listener failed",
        ))
    })));

    let error = test_event("failure").unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(error.to_string(), "listener failed");
    clear_listener();
}

#[test]
fn callback_can_replace_listener_reentrantly_and_macro_evaluates_once() {
    let _lock = test_lock();
    clear_listener();

    let replacement_calls = Arc::new(AtomicUsize::new(0));
    let replacement_count = Arc::clone(&replacement_calls);
    let replacement: TestEventListener = Arc::new(move |name, _| {
        assert_eq!(name, "second");
        replacement_count.fetch_add(1, Ordering::SeqCst);
        Ok(value("ignored"))
    });
    let first_calls = Arc::new(AtomicUsize::new(0));
    let first_count = Arc::clone(&first_calls);
    let replacement_for_first = Arc::clone(&replacement);
    set_test_event_listener(Some(Arc::new(move |name, _| {
        assert_eq!(name, "first");
        first_count.fetch_add(1, Ordering::SeqCst);
        set_test_event_listener(Some(Arc::clone(&replacement_for_first)));
        Ok(value("ignored"))
    })));

    let name_calls = Arc::new(AtomicUsize::new(0));
    let name_count = Arc::clone(&name_calls);
    let payload_calls = Arc::new(AtomicUsize::new(0));
    let payload_count = Arc::clone(&payload_calls);
    let payload: CoreIrValue = value("payload");
    assert!(
        jax::test_event!(
            {
                name_count.fetch_add(1, Ordering::SeqCst);
                "first"
            },
            {
                payload_count.fetch_add(1, Ordering::SeqCst);
                Arc::clone(&payload)
            }
        )
        .is_ok()
    );
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(name_calls.load(Ordering::SeqCst), 1);
    assert_eq!(payload_calls.load(Ordering::SeqCst), 1);

    assert!(jax::macros::_src::util::test_event!("second").is_ok());
    assert_eq!(replacement_calls.load(Ordering::SeqCst), 1);
    clear_listener();
}

#[test]
fn multi_argument_macro_evaluates_name_before_arguments_with_or_without_listener() {
    let _lock = test_lock();
    clear_listener();

    let order = Arc::new(Mutex::new(Vec::new()));
    let name_order = Arc::clone(&order);
    let arg_one_order = Arc::clone(&order);
    let arg_two_order = Arc::clone(&order);
    assert!(
        jax::test_event!(
            {
                name_order.lock().unwrap().push("name-absent");
                "absent"
            },
            {
                arg_one_order.lock().unwrap().push("arg-one-absent");
                value(1_i32)
            },
            {
                arg_two_order.lock().unwrap().push("arg-two-absent");
                value(2_i32)
            }
        )
        .is_ok()
    );
    assert_eq!(
        *order.lock().unwrap(),
        vec!["name-absent", "arg-one-absent", "arg-two-absent"]
    );

    let callback_order = Arc::clone(&order);
    set_test_event_listener(Some(Arc::new(move |_, _| {
        callback_order.lock().unwrap().push("callback");
        Ok(value("ignored"))
    })));
    order.lock().unwrap().clear();
    let name_order = Arc::clone(&order);
    let arg_one_order = Arc::clone(&order);
    let arg_two_order = Arc::clone(&order);
    assert!(
        jax::test_event!(
            {
                name_order.lock().unwrap().push("name-present");
                "present"
            },
            {
                arg_one_order.lock().unwrap().push("arg-one-present");
                value(3_i32)
            },
            {
                arg_two_order.lock().unwrap().push("arg-two-present");
                value(4_i32)
            }
        )
        .is_ok()
    );
    assert_eq!(
        *order.lock().unwrap(),
        vec![
            "name-present",
            "arg-one-present",
            "arg-two-present",
            "callback"
        ]
    );
    clear_listener();
}

struct DropProbe {
    dropped: Arc<AtomicBool>,
    replacement: Mutex<Option<TestEventListener>>,
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
        set_test_event_listener(self.replacement.lock().unwrap().take());
    }
}

#[test]
fn replacing_listener_drops_old_callback_after_releasing_the_lock() {
    let _lock = test_lock();
    clear_listener();
    let dropped = Arc::new(AtomicBool::new(false));
    let replacement: TestEventListener = Arc::new(|_, _| Ok(value("replacement")));
    let probe = DropProbe {
        dropped: Arc::clone(&dropped),
        replacement: Mutex::new(Some(Arc::clone(&replacement))),
    };
    set_test_event_listener(Some(Arc::new(move |_, _| {
        let _ = &probe;
        Ok(value("old"))
    })));
    set_test_event_listener(Some(Arc::clone(&replacement)));
    assert!(dropped.load(Ordering::SeqCst));
    assert!(get_test_event_listener().is_some_and(|current| Arc::ptr_eq(&current, &replacement)));
    clear_listener();
}
