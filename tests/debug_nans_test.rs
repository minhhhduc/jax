//! Port of `jax/tests/debug_nans_test.py` (NaN/error-check registry basics).

use jax::_src::error_check::{check_error_code, clear_error_list, register_error, NO_ERROR};

#[test]
fn error_check_handles_no_error_and_registered_nan_message() {
    clear_error_list();
    assert!(check_error_code(NO_ERROR).is_ok());
    let code = register_error("Invalid value (nan) encountered in jit(f)", "test.rs:10");
    let err = check_error_code(code).unwrap_err();
    assert_eq!(err.code, code);
    assert!(err.message.contains("nan"));
    assert_eq!(err.traceback, "test.rs:10");
    clear_error_list();
}
