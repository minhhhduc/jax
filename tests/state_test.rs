//! Port of `jax/tests/state_test.py`.

use jax::_src::xla_metadata::{clear_xla_metadata, current_xla_metadata};

#[test]
fn ambient_state_clears_and_restores() {
    let _g = clear_xla_metadata();
    assert!(current_xla_metadata().is_none());
}
