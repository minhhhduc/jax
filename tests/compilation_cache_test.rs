//! Port of core cases from `jax/tests/compilation_cache_test.py`.
use jax::_src::compilation_cache::MemoryCache;
use jax::_src::compilation_cache_interface::CacheInterface;

#[test]
fn memory_cache_put_get_overwrite() {
    let cache = MemoryCache::new();
    assert!(cache.is_empty());
    cache.put("k", b"v1").unwrap();
    assert_eq!(cache.get("k").unwrap().as_deref(), Some(b"v1".as_slice()));
    cache.put("k", b"v2").unwrap();
    assert_eq!(cache.get("k").unwrap().as_deref(), Some(b"v2".as_slice()));
    assert_eq!(cache.len(), 1);
}

#[test]
fn experimental_cache_facade_sets_and_resets_runtime_state() {
    jax::experimental::compilation_cache::set_cache_dir("target/test-compilation-cache");
    assert_eq!(
        jax::experimental::compilation_cache::cache_dir(),
        Some(std::path::PathBuf::from("target/test-compilation-cache"))
    );
    jax::_src::compilation_cache::set_initialized(true);
    jax::experimental::compilation_cache::reset_cache();
    assert!(!jax::_src::compilation_cache::is_initialized());
    assert_eq!(
        jax::experimental::compilation_cache::cache_dir(),
        Some(std::path::PathBuf::from("target/test-compilation-cache"))
    );
}
