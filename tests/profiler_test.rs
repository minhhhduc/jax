//! Port of core cases from `jax/tests/profiler_test.py`.
use jax::profiler::{active_server_port, start_server, stop_server, ProfileOptions};

#[test]
fn profiler_server_lifecycle() {
    stop_server();
    let _ = ProfileOptions::default();
    assert!(active_server_port().is_none());
    assert!(start_server(18080).is_ok());
    assert_eq!(active_server_port(), Some(18080));
    assert!(start_server(18081).is_err());
    stop_server();
    assert!(active_server_port().is_none());
}
