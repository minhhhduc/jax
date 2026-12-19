//! Port of `jax/tests/profiler_session_test.py`.

use jax::_src::profiler::{active_server_port, start_server, stop_server, ProfileOptions};

#[test]
fn profiler_server_lifecycle_tracks_active_port() {
    stop_server();
    assert_eq!(active_server_port(), None);
    start_server(9999).unwrap();
    assert_eq!(active_server_port(), Some(9999));
    stop_server();
    assert_eq!(active_server_port(), None);
    let _ = ProfileOptions::default();
}
