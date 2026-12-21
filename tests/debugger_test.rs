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
    use jax::_src::debugger::core::{
        DebuggerFrame, get_debugger, try_register_debugger, validate_breakpoint_args,
    };
    use std::sync::Arc;

    assert!(validate_breakpoint_args(false, false).is_ok());
    assert!(validate_breakpoint_args(true, false).is_ok());
    assert!(validate_breakpoint_args(false, true).is_ok());
    assert!(
        validate_breakpoint_args(true, true)
            .unwrap_err()
            .to_string()
            .contains("mutually exclusive")
    );

    let name = "debugger_test_unique_backend";
    let cb = Arc::new(|_msg: &str| {});
    assert!(try_register_debugger(name, cb.clone(), 50).is_ok());
    assert!(
        try_register_debugger(name, cb, 50)
            .unwrap_err()
            .to_string()
            .contains("already registered.")
    );
    assert!(get_debugger(Some(name)).is_ok());

    let frame = DebuggerFrame::new(
        "f.rs",
        Default::default(),
        Default::default(),
        "let x = 1;",
        vec!["let x = 1;".to_owned()],
        1,
        Some(0),
    );
    assert_eq!(frame.offset, Some(0));
}

#[test]
fn debugger_frame_metadata_preserves_source_offsets() {
    use jax::_src::core::CoreIrValue;
    use jax::_src::debugger::core::{DebuggerFrame, DebuggerFrameInfo};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let value: CoreIrValue = Arc::new(7_i64);
    let frame = DebuggerFrame::from_frame_info(DebuggerFrameInfo::new(
        "f.py",
        BTreeMap::from([(String::from("x"), value)]),
        "x + 1",
        vec!["x = 7".into(), "x + 1".into()],
        3,
        2,
    ));
    assert_eq!(frame.offset, Some(1));
    assert_eq!(frame.source.len(), 2);
    assert!(frame.locals.contains_key("x"));
    assert!(frame.globals.is_empty());

    let invalid = DebuggerFrame::from_frame_info(DebuggerFrameInfo::new(
        "eval",
        Default::default(),
        "",
        vec!["one".into()],
        10,
        1,
    ));
    assert_eq!(invalid.offset, None);
    assert!(invalid.source.is_empty());
}
