use std::sync::{Arc, Barrier, Mutex, OnceLock};

use jax::_src::deprecations::{self, ErrorClass, WarningFilter};
use jax::_src::test_warning_util::{
    ignore_warning, install_threadsafe_warning_handlers, python_re_match, raise_on_warnings,
    record_warnings,
};

/// Serializes tests that observe the process-wide warning store.
static WARNING_STATE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn warning_state_lock() -> std::sync::MutexGuard<'static, ()> {
    WARNING_STATE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("warning state test lock poisoned")
}

fn emit(message: &str, category: &str) -> Result<(), deprecations::DeprecationError> {
    deprecations::warn_with_category(message, category, 1_u8)
}

#[test]
fn record_captures_warnings_in_scope_only() {
    let _lock = warning_state_lock();
    // A thread-local recorder observes the warning without delivering it.
    {
        let recorder = record_warnings();
        emit("scoped warning", "UserWarning").unwrap();
        let captured = recorder.warnings();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].message, "scoped warning");
        assert_eq!(captured[0].category, "UserWarning");
        assert_eq!(recorder.take().len(), 1);
        assert!(recorder.is_empty());
    }
    // After the scope drops the warning is delivered normally again.
    deprecations::clear_warnings();
    emit("after scope", "UserWarning").unwrap();
    let stored = deprecations::take_warnings();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].message, "after scope");
    assert!(record_warnings().is_empty());
}

#[test]
fn recorders_nest_and_the_inner_scope_claims_first() {
    let outer = record_warnings();
    {
        let inner = record_warnings();
        emit("inner", "UserWarning").unwrap();
        assert_eq!(inner.len(), 1);
        assert!(outer.is_empty());
    }
    emit("outer", "UserWarning").unwrap();
    assert_eq!(outer.len(), 1);
    assert_eq!(outer.warnings()[0].message, "outer");
}

#[test]
fn raise_on_warnings_promotes_to_the_source_error() {
    let _guard = raise_on_warnings();
    let error = emit("loud", "UserWarning").unwrap_err();
    assert_eq!(error.class, ErrorClass::Custom("UserWarning".to_owned()));
    assert_eq!(error.message, "loud");
}

#[test]
fn ignore_warning_matches_message_and_category() {
    let _lock = warning_state_lock();
    deprecations::clear_warnings();
    {
        let _guard = ignore_warning(Some("deprecated.*use new"), Some("UserWarning"));
        emit("deprecated: please use new", "UserWarning").unwrap();
        // A different category is not ignored and reaches the store.
        emit("deprecated: please use new", "FutureWarning").unwrap();
    }
    let stored = deprecations::take_warnings();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].category, "FutureWarning");
}

#[test]
fn captures_are_thread_isolated() {
    let _lock = warning_state_lock();
    deprecations::clear_warnings();
    let barrier = Arc::new(Barrier::new(2));
    let barrier_a = Arc::clone(&barrier);
    let barrier_b = Arc::clone(&barrier);

    let first = std::thread::spawn(move || {
        let recorder = record_warnings();
        barrier_a.wait();
        emit("thread a", "UserWarning").unwrap();
        barrier_a.wait();
        recorder.warnings()
    });
    let second = std::thread::spawn(move || {
        let recorder = record_warnings();
        barrier_b.wait();
        emit("thread b", "UserWarning").unwrap();
        barrier_b.wait();
        recorder.warnings()
    });

    let messages_a: Vec<String> = first
        .join()
        .unwrap()
        .into_iter()
        .map(|warning| warning.message)
        .collect();
    let messages_b: Vec<String> = second
        .join()
        .unwrap()
        .into_iter()
        .map(|warning| warning.message)
        .collect();
    assert_eq!(messages_a, vec!["thread a".to_owned()]);
    assert_eq!(messages_b, vec!["thread b".to_owned()]);
    // Neither thread's recording leaked into the process-wide store.
    assert!(deprecations::take_warnings().is_empty());

    // The source helper has no process-wide hook to install in the port.
    install_threadsafe_warning_handlers();
    let _ = WarningFilter::Always;
}

#[test]
fn regex_subset_matches_like_re_match() {
    assert!(python_re_match("boom", "boom now"));
    assert!(!python_re_match("boom", "no boom"));
    assert!(python_re_match("^boom", "boom"));
    // `re.match` anchors at the start, so a trailing `$` cannot skip a prefix.
    assert!(!python_re_match("boom$", "a boom"));
    assert!(python_re_match("boom$", "boom"));
    assert!(!python_re_match("boom$", "boom now"));
    assert!(python_re_match(".*boom", "no boom here"));
    assert!(python_re_match(".*boom$", "no boom"));
    assert!(!python_re_match(".*boom$", "no boom here"));
    assert!(python_re_match("a.*b.*c", "a1b2c3"));
    assert!(!python_re_match("a.*b.*c", "a1c2b"));
    assert!(python_re_match("", "anything"));
}
