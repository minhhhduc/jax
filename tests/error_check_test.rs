//! Port of core cases from `jax/tests/error_check_test.py`.
use jax::_src::error_check::{check_error_code, clear_error_list, register_error, NO_ERROR};

#[test]
fn error_check_registry_round_trip() {
    clear_error_list();
    assert!(check_error_code(NO_ERROR).is_ok());
    let code = register_error("bad index", "frame0");
    let err = check_error_code(code).unwrap_err();
    assert_eq!(err.message, "bad index");
    assert_eq!(err.traceback, "frame0");
    assert!(check_error_code(code + 99).is_err());
    clear_error_list();
}
