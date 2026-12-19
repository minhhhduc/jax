//! Port of `jax/tests/debugging_primitives_test.py`.

use jax::_src::debugging::core::register_debugger;
use std::sync::Arc;

#[test]
fn debugger_backend_registration_succeeds() {
    register_debugger("test_noop_backend", Arc::new(|_msg| {}), -100);
}
