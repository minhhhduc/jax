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
