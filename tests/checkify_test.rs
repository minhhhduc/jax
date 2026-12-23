//! Port of core cases from `jax/tests/checkify_test.py`.
use jax::_src::checkify::{CheckifyError, ErrorCategory};

#[test]
fn checkify_error_throw_semantics() {
    assert!(CheckifyError::ok().throw().is_ok());
    let e = CheckifyError::fail(1, ErrorCategory::Index, "index out of bounds");
    assert_eq!(e.throw().unwrap_err(), "index out of bounds");
    let e2 = CheckifyError::fail(2, ErrorCategory::NaN, "nan encountered");
    assert_eq!(e2.category, Some(ErrorCategory::NaN));
}
