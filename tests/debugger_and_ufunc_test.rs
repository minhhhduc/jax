use std::sync::{Arc, Mutex};

use jax::_src::debugger::core::{breakpoint, current_debuggers, register_debugger};
use jax::_src::numpy::ufunc_api::UfuncInfo;
use jax::experimental::key_reuse::KeyReuseTracker;

#[test]
fn debugger_registry_ufunc_info_and_key_reuse_tracker() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_hi = Arc::clone(&seen);
    register_debugger(
        "low_pr128",
        Arc::new(|_| {}),
        1,
    );
    register_debugger(
        "high_pr128",
        Arc::new(move |msg| {
            seen_hi.lock().unwrap().push(msg.to_owned());
        }),
        10,
    );
    let names = current_debuggers();
    assert_eq!(names[0], "high_pr128");
    assert!(breakpoint("hit"));
    assert_eq!(*seen.lock().unwrap(), vec!["hit"]);

    let add = UfuncInfo::new("add", 2, 1, Some("0"));
    assert_eq!(add.nargs(), 3);
    assert_eq!(add.identity.as_deref(), Some("0"));
    assert!(add.is_binary() && !add.is_unary());
    assert_eq!(add.to_string(), "<jnp.ufunc 'add'>");
    assert!(add.check_call_unsupported_args(false, false).is_ok());
    assert!(add.check_call_unsupported_args(true, false).unwrap_err().to_string().contains("out argument of <jnp.ufunc 'add'>"));
    assert!(add.check_call_unsupported_args(false, true).unwrap_err().to_string().contains("where argument of <jnp.ufunc 'add'>"));
    assert!(UfuncInfo::at_inplace_warning(true).unwrap().contains("inplace=False"));
    assert!(UfuncInfo::at_inplace_warning(false).is_none());

    let mut tracker = KeyReuseTracker::new();
    assert!(!tracker.is_consumed(42));
    tracker.consume(42).unwrap();
    assert!(tracker.is_consumed(42));
    assert_eq!(tracker.consumed_count(), 1);
    assert!(tracker.consume(42).is_err());
}
