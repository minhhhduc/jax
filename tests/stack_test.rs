//! Port of `jax/tests/stack_test.rs` (port of `jax/tests/stack_test.py`).

use jax::_src::traceback_util::{exclude_paths, register_exclusion, JAX_MESSAGE_APPEND};

#[test]
fn traceback_exclusion_registers_and_snapshots_paths() {
    assert!(JAX_MESSAGE_APPEND.contains("JAX-internal frames"));
    register_exclusion("/fake/jax/internal/path");
    let paths = exclude_paths();
    assert!(paths.iter().any(|p| p == "/fake/jax/internal/path"));
}
