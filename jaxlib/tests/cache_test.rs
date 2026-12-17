use jaxlib::cache::{CacheKey, CacheValue, NativeCache, WeakToken};

#[test]
fn native_cache_ffi_preserves_lru_stats_and_weak_lifetime() {
    let cache = NativeCache::strong(2).expect("load cache ABI");
    let one = CacheKey::strong(b"one".to_vec());
    let two = CacheKey::strong(b"two".to_vec());
    let three = CacheKey::strong(b"three".to_vec());
    cache.insert(&one, &CacheValue::new(b"1".to_vec())).unwrap();
    cache.insert(&two, &CacheValue::new(b"2".to_vec())).unwrap();
    assert_eq!(cache.lookup(&one).unwrap().unwrap().as_bytes(), b"1");
    cache
        .insert(&three, &CacheValue::new(b"3".to_vec()))
        .unwrap();
    assert!(cache.lookup(&two).unwrap().is_none());
    assert_eq!(cache.lookup(&one).unwrap().unwrap().as_bytes(), b"1");
    let info = cache.info().unwrap();
    assert_eq!(info.maxsize, 2);
    assert_eq!(info.currsize, 2);
    assert_eq!(info.hits, 2);
    assert_eq!(info.misses, 1);

    let weak_cache = NativeCache::weak(4).expect("load weak cache ABI");
    let (token, target) = WeakToken::new();
    let weak_key = CacheKey::weak(b"weak".to_vec(), token);
    weak_cache
        .insert(&weak_key, &CacheValue::new(b"live".to_vec()))
        .unwrap();
    assert_eq!(
        weak_cache.lookup(&weak_key).unwrap().unwrap().as_bytes(),
        b"live"
    );
    drop(target);
    assert!(weak_cache.lookup(&weak_key).unwrap().is_none());
    assert_eq!(weak_cache.info().unwrap().currsize, 0);
}
