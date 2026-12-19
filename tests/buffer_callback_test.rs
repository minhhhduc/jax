//! Port of core cases from `jax/tests/buffer_callback_test.py`.
use jax::_src::buffer_callback::BufferCallbackOptions;

#[test]
fn buffer_callback_defaults() {
    let opts = BufferCallbackOptions::default();
    assert!(!opts.command_buffer_compatible);
    assert!(!opts.side_effect);
}
