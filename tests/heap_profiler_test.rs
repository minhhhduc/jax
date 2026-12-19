//! Port of `jax/tests/heap_profiler_test.py`.

use jax::_src::profiler::{active_server_port, stop_server};

#[test]
fn heap_profiler_stop_server_is_idempotent() {
    stop_server();
    stop_server();
    assert_eq!(active_server_port(), None);
}
