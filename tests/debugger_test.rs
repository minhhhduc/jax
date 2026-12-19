//! Port of core cases from `jax/tests/debugger_test.py`.
use jax::_src::debugger::cli_debugger::DEBUGGER_NAME as CLI;
use jax::_src::debugger::colab_debugger::DEBUGGER_NAME as COLAB;
use jax::_src::debugger::web_debugger::DEBUGGER_NAME as WEB;

#[test]
fn debugger_backend_names_are_distinct() {
    assert_ne!(CLI, COLAB);
    assert_ne!(CLI, WEB);
    assert_ne!(COLAB, WEB);
}

#[test]
fn debugger_core_helpers_match_upstream() {
    use std::sync::Arc;
    use jax::_src::debugger::core::{
        get_debugger, try_register_debugger, validate_breakpoint_args, DebuggerFrame,
    };

    assert!(validate_breakpoint_args(false, false).is_ok());
    assert!(validate_breakpoint_args(true, false).is_ok());
    assert!(validate_breakpoint_args(false, true).is_ok());
    assert!(validate_breakpoint_args(true, true)
        .unwrap_err()
        .to_string()
        .contains("mutually exclusive"));

    let name = "debugger_test_unique_backend";
    let cb = Arc::new(|_msg: &str| {});
    assert!(try_register_debugger(name, cb.clone(), 50).is_ok());
    assert!(try_register_debugger(name, cb, 50)
        .unwrap_err()
        .to_string()
        .contains("already registered."));
    assert!(get_debugger(Some(name)).is_ok());

    let frame = DebuggerFrame {
        filename: "f.rs".to_owned(),
        code_context: "let x = 1;".to_owned(),
        source: vec!["let x = 1;".to_owned()],
        lineno: 1,
        offset: Some(0),
    };
    assert_eq!(frame.offset, Some(0));
}
