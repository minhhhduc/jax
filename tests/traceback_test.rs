//! Port of `jax/tests/traceback_test.py`.

use jax::_src::traceback_util::{exclude_paths, register_exclusion, SIMPLIFIED_TB_MSG};

#[test]
fn traceback_util_messages_and_exclusions() {
    assert!(SIMPLIFIED_TB_MSG.contains("JAX_TRACEBACK_FILTERING=off"));
    register_exclusion("/fake/traceback/dir");
    assert!(exclude_paths().iter().any(|p| p == "/fake/traceback/dir"));
}
