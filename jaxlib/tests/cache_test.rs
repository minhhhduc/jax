use jaxlib::cache::{CacheError, CacheKey, CacheValue, KeyProtocol, StrongLruCache};

#[test]
fn extracted_strong_engine_preserves_sharded_lru_and_ownership() {
    let cache = StrongLruCache::new(2).expect("load cache ABI");
    let one = CacheKey::new(b"one".to_vec());
    let two = CacheKey::new(b"two".to_vec());
    let three = CacheKey::new(b"three".to_vec());
    cache.insert(&one, &CacheValue::new(b"1".to_vec())).unwrap();
    cache.insert(&two, &CacheValue::new(b"2".to_vec())).unwrap();
    assert_eq!(cache.lookup(&one).unwrap().unwrap().as_bytes(), b"1");
    cache
        .insert(&three, &CacheValue::new(b"3".to_vec()))
        .unwrap();
    assert!(cache.lookup(&two).unwrap().is_none());
    assert_eq!(cache.lookup(&one).unwrap().unwrap().as_bytes(), b"1");
    let info = cache.info().unwrap();
    assert_eq!(info.hits, 2);
    assert_eq!(info.misses, 1);
    assert_eq!(info.currsize, 2);
    assert_eq!(info.maxsize, 2);
    struct FailingEquality;
    impl KeyProtocol for FailingEquality {
        fn hash(&self, _key: &[u8]) -> Result<u64, CacheError> {
            Ok(7)
        }
        fn equal(&self, _left: &[u8], _right: &[u8]) -> Result<bool, CacheError> {
            Err(CacheError::Callback("equality rejected".to_owned()))
        }
    }
    let failing = StrongLruCache::with_protocol(FailingEquality, 2, 1).unwrap();
    failing
        .insert(
            &CacheKey::new(b"first".to_vec()),
            &CacheValue::new(b"1".to_vec()),
        )
        .unwrap();
    let error = failing
        .insert(
            &CacheKey::new(b"second".to_vec()),
            &CacheValue::new(b"2".to_vec()),
        )
        .unwrap_err();
    assert_eq!(error, CacheError::Callback("equality rejected".to_owned()));
}
