//! Port of core cases from `jax/tests/profiler_test.py`.
use jax::profiler::{ProfileOptions, active_server_port, start_server, stop_server};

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

#[test]
fn experimental_profiler_native_boundary_validates_and_forwards() {
    use std::path::Path;
    use std::sync::Arc;

    use jax::experimental::profiler::{
        get_profiled_instructions_proto, set_profiled_instructions_provider,
    };

    set_profiled_instructions_provider(None);
    assert!(
        get_profiled_instructions_proto("")
            .unwrap_err()
            .contains("must not be empty")
    );
    assert!(
        get_profiled_instructions_proto("/tmp/profile")
            .unwrap_err()
            .contains("provider is not registered")
    );

    set_profiled_instructions_provider(Some(Arc::new(|path: &Path| {
        assert_eq!(path, Path::new("/tmp/profile"));
        Ok(vec![1, 2, 3])
    })));
    assert_eq!(
        get_profiled_instructions_proto("/tmp/profile").unwrap(),
        vec![1, 2, 3]
    );
    set_profiled_instructions_provider(None);
}
