use jax::_src::compilation_cache::{is_initialized as cache_init, set_initialized, MemoryCache};
use jax::_src::compilation_cache_interface::CacheInterface;
use jax::_src::distributed::{current_state, initialize, is_initialized as dist_init, shutdown};
use jax::_src::profiler::{active_server_port, start_server, stop_server, ProfileOptions};
use jax::_src::test_loader::matches_filter;

#[test]
fn infra_helpers_behave_as_expected() {
    let cache = MemoryCache::new();
    assert!(cache.is_empty());
    cache.put("k1", b"val").unwrap();
    assert_eq!(cache.get("k1").unwrap().as_deref(), Some(b"val".as_slice()));
    assert_eq!(cache.len(), 1);
    set_initialized(true);
    assert!(cache_init());
    set_initialized(false);

    shutdown();
    assert!(!dist_init());
    assert!(initialize(Some("127.0.0.1:1234".into()), 2, 0).is_ok());
    assert!(initialize(None, 1, 0).is_err());
    assert_eq!(current_state().unwrap().num_processes, 2);
    shutdown();
    assert!(!dist_init());

    stop_server();
    let _opts = ProfileOptions::default();
    assert!(start_server(9999).is_ok());
    assert_eq!(active_server_port(), Some(9999));
    assert!(start_server(9998).is_err());
    stop_server();
    assert!(active_server_port().is_none());

    assert!(matches_filter("foo_bar_test", None));
    assert!(matches_filter("foo_bar_test", Some("bar")));
    assert!(!matches_filter("foo_bar_test", Some("baz")));
}
