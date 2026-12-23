use jaxlib::cache::{
    CacheError, CacheKey, CacheValue, KeyProtocol, ObjectKeyInput, StrongLruCache, WeakLruCache,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, Weak};
use std::thread;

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

#[test]
fn extracted_callable_hook_deduplicates_inflight_computation() {
    #[derive(Clone)]
    struct Computing {
        calls: Arc<AtomicUsize>,
    }
    impl KeyProtocol for Computing {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut hash);
            Ok(std::hash::Hasher::finish(&hash))
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn compute(&self, _key: &[u8]) -> Result<Vec<u8>, CacheError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            thread::sleep(std::time::Duration::from_millis(25));
            Ok(b"computed".to_vec())
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let cache = Arc::new(
        StrongLruCache::with_protocol(
            Computing {
                calls: Arc::clone(&calls),
            },
            8,
            1,
        )
        .unwrap(),
    );
    let barrier = Arc::new(Barrier::new(2));
    let mut workers = Vec::new();
    for _ in 0..2 {
        let cache = Arc::clone(&cache);
        let barrier = Arc::clone(&barrier);
        workers.push(thread::spawn(move || {
            let key = CacheKey::new(b"same".to_vec());
            barrier.wait();
            cache.call(&key).unwrap().as_bytes().to_vec()
        }));
    }
    assert_eq!(workers.pop().unwrap().join().unwrap(), b"computed");
    assert_eq!(workers.pop().unwrap().join().unwrap(), b"computed");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(cache.info().unwrap().misses, 1);
}

#[test]
fn lookup_during_inflight_compute_is_a_safe_miss() {
    #[derive(Clone)]
    struct Blocking {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }
    impl KeyProtocol for Blocking {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut hash);
            Ok(std::hash::Hasher::finish(&hash))
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn compute(&self, _key: &[u8]) -> Result<Vec<u8>, CacheError> {
            self.entered.wait();
            self.release.wait();
            Ok(b"done".to_vec())
        }
    }
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let cache = Arc::new(
        StrongLruCache::with_protocol(
            Blocking {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            },
            8,
            1,
        )
        .unwrap(),
    );
    let worker_cache = Arc::clone(&cache);
    let worker = thread::spawn(move || {
        let key = CacheKey::new(b"blocked".to_vec());
        worker_cache.call(&key).unwrap().as_bytes().to_vec()
    });
    entered.wait();
    let key = CacheKey::new(b"blocked".to_vec());
    assert!(cache.lookup(&key).unwrap().is_none());
    release.wait();
    assert_eq!(worker.join().unwrap(), b"done");
}
#[test]
fn callback_errors_are_thread_local() {
    #[derive(Clone)]
    struct FailingHash {
        barrier: Arc<Barrier>,
    }
    impl KeyProtocol for FailingHash {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            self.barrier.wait();
            Err(CacheError::Callback(format!(
                "hash failed for {}",
                String::from_utf8_lossy(key)
            )))
        }
        fn equal(&self, _left: &[u8], _right: &[u8]) -> Result<bool, CacheError> {
            Ok(false)
        }
    }
    let cache = Arc::new(
        StrongLruCache::with_protocol(
            FailingHash {
                barrier: Arc::new(Barrier::new(2)),
            },
            8,
            1,
        )
        .unwrap(),
    );
    let mut workers = Vec::new();
    for key in [b"left".to_vec(), b"right".to_vec()] {
        let cache = Arc::clone(&cache);
        workers.push(thread::spawn(move || {
            cache
                .insert(&CacheKey::new(key), &CacheValue::new(b"x".to_vec()))
                .unwrap_err()
        }));
    }
    let mut messages = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .collect::<Vec<_>>();
    messages.sort_by_key(|error| error.to_string());
    assert_eq!(
        messages[0],
        CacheError::Callback("hash failed for left".to_owned())
    );
    assert_eq!(
        messages[1],
        CacheError::Callback("hash failed for right".to_owned())
    );
}

#[test]
fn structured_key_retains_parts_and_preserves_source_comparison_order() {
    #[derive(Clone, Copy)]
    struct Structured;
    impl KeyProtocol for Structured {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn structured_hash(&self, key: &ObjectKeyInput<'_>) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key.context, &mut hasher);
            for value in key.kwnames {
                std::hash::Hash::hash(value, &mut hasher);
            }
            for value in key.args {
                std::hash::Hash::hash(value, &mut hasher);
            }
            std::hash::Hash::hash(&key.treedef, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
    }
    let cache = StrongLruCache::with_protocol(Structured, 8, 1).unwrap();
    let context = jaxlib::cache::CacheObject::new(b"context".to_vec());
    let keyword = jaxlib::cache::CacheObject::new(b"name".to_vec());
    let argument = jaxlib::cache::CacheObject::new(b"argument".to_vec());
    let treedef = jaxlib::cache::CacheObject::new(b"tree".to_vec());
    let key = jaxlib::cache::StructuredCacheKey::new(
        context.clone(),
        vec![keyword.clone()],
        vec![argument.clone()],
        Some(treedef.clone()),
    );
    cache
        .insert_structured(&key, &CacheValue::new(b"value".to_vec()))
        .unwrap();
    drop(key);
    let equal_values = jaxlib::cache::StructuredCacheKey::new(
        jaxlib::cache::CacheObject::new(b"context".to_vec()),
        vec![keyword],
        vec![jaxlib::cache::CacheObject::new(b"argument".to_vec())],
        Some(jaxlib::cache::CacheObject::new(b"tree".to_vec())),
    );
    assert_eq!(
        cache
            .lookup_structured(&equal_values)
            .unwrap()
            .unwrap()
            .as_bytes(),
        b"value"
    );
    let different_keyword = jaxlib::cache::StructuredCacheKey::new(
        context,
        vec![jaxlib::cache::CacheObject::new(b"name".to_vec())],
        vec![argument],
        Some(treedef),
    );
    assert!(
        cache
            .lookup_structured(&different_keyword)
            .unwrap()
            .is_none()
    );
}

#[test]
fn structured_key_equality_checks_treedef_before_context() {
    #[derive(Clone)]
    struct Ordered {
        events: Arc<Mutex<Vec<String>>>,
    }
    impl KeyProtocol for Ordered {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn structured_hash(&self, _key: &ObjectKeyInput<'_>) -> Result<u64, CacheError> {
            self.events.lock().unwrap().push("hash".to_owned());
            Ok(7)
        }
        fn object_equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            self.events.lock().unwrap().push(format!(
                "equal:{}:{}",
                String::from_utf8_lossy(left),
                String::from_utf8_lossy(right)
            ));
            Ok(left == right)
        }
    }
    let events = Arc::new(Mutex::new(Vec::new()));
    let cache = StrongLruCache::with_protocol(
        Ordered {
            events: Arc::clone(&events),
        },
        8,
        1,
    )
    .unwrap();
    let keyword = jaxlib::cache::CacheObject::new(b"name".to_vec());
    let first = jaxlib::cache::StructuredCacheKey::new(
        jaxlib::cache::CacheObject::new(b"context-a".to_vec()),
        vec![keyword.clone()],
        vec![jaxlib::cache::CacheObject::new(b"arg".to_vec())],
        Some(jaxlib::cache::CacheObject::new(b"tree-a".to_vec())),
    );
    cache
        .insert_structured(&first, &CacheValue::new(b"value".to_vec()))
        .unwrap();
    events.lock().unwrap().clear();
    let second = jaxlib::cache::StructuredCacheKey::new(
        jaxlib::cache::CacheObject::new(b"context-b".to_vec()),
        vec![keyword],
        vec![jaxlib::cache::CacheObject::new(b"arg".to_vec())],
        Some(jaxlib::cache::CacheObject::new(b"tree-b".to_vec())),
    );
    assert!(cache.lookup_structured(&second).unwrap().is_none());
    let recorded = events.lock().unwrap();
    assert_eq!(recorded.first().map(String::as_str), Some("hash"));
    // GroupSse2 (kWidth=16) probes mirrored slot 0/8 twice when capacity=8;
    // GroupScalar/GroupNeon (kWidth=8) probes it once. Either way only treedef
    // equality may run before short-circuiting ahead of context/args.
    let expected_comparisons = if cfg!(target_arch = "x86_64") { 2 } else { 1 };
    assert_eq!(recorded.len(), 1 + expected_comparisons);
    assert!(recorded[1..].iter().all(|event| event == "equal:tree-a:tree-b"));
}

#[test]
fn weak_cache_uses_explicit_lifetime_expiration_hook() {
    #[derive(Clone, Copy)]
    struct WeakProtocol;
    impl KeyProtocol for WeakProtocol {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn structured_hash(&self, key: &ObjectKeyInput<'_>) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key.context, &mut hasher);
            for value in key.args {
                std::hash::Hash::hash(value, &mut hasher);
            }
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn weak_hash(&self, keys: &[&[u8]]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            for key in keys {
                std::hash::Hash::hash(key, &mut hasher);
            }
            Ok(std::hash::Hasher::finish(&hasher))
        }
    }
    let cache = WeakLruCache::with_protocol(WeakProtocol, 8, 1).unwrap();
    let weak = jaxlib::cache::CacheObject::new(b"weak".to_vec());
    let key = jaxlib::cache::WeakStructuredCacheKey::new(
        vec![weak.clone()],
        jaxlib::cache::StructuredCacheKey::new(
            jaxlib::cache::CacheObject::new(b"context".to_vec()),
            vec![],
            vec![jaxlib::cache::CacheObject::new(b"arg".to_vec())],
            None,
        ),
    );
    cache
        .insert_structured(&key, &CacheValue::new(b"value".to_vec()))
        .unwrap();
    assert_eq!(
        cache.lookup_structured(&key).unwrap().unwrap().as_bytes(),
        b"value"
    );
    cache.expire(&weak).unwrap();
    assert!(cache.lookup_structured(&key).unwrap().is_none());
}

#[test]
fn weak_cache_compares_equal_distinct_referents_and_expires_on_last_drop() {
    #[derive(Clone)]
    struct WeakProtocol {
        fail_equal: Arc<AtomicUsize>,
    }
    impl KeyProtocol for WeakProtocol {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn structured_hash(&self, key: &ObjectKeyInput<'_>) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key.context, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn weak_hash(&self, keys: &[&[u8]]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            for key in keys {
                std::hash::Hash::hash(key, &mut hasher);
            }
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn weak_equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            if self.fail_equal.load(Ordering::SeqCst) != 0 {
                return Err(CacheError::Callback("weak equality rejected".into()));
            }
            Ok(left == right)
        }
    }
    let protocol = WeakProtocol {
        fail_equal: Arc::new(AtomicUsize::new(0)),
    };
    let cache = WeakLruCache::with_protocol(protocol.clone(), 8, 1).unwrap();
    let weak_one = jaxlib::cache::CacheObject::new(b"same".to_vec());
    let key_one = jaxlib::cache::WeakStructuredCacheKey::new(
        vec![weak_one.clone()],
        jaxlib::cache::StructuredCacheKey::new(
            jaxlib::cache::CacheObject::new(b"context".to_vec()),
            vec![],
            vec![],
            None,
        ),
    );
    cache
        .insert_structured(&key_one, &CacheValue::new(b"value".to_vec()))
        .unwrap();
    let weak_two = jaxlib::cache::CacheObject::new(b"same".to_vec());
    let key_two = jaxlib::cache::WeakStructuredCacheKey::new(
        vec![weak_two.clone()],
        jaxlib::cache::StructuredCacheKey::new(
            jaxlib::cache::CacheObject::new(b"context".to_vec()),
            vec![],
            vec![],
            None,
        ),
    );
    assert_eq!(
        cache
            .lookup_structured(&key_two)
            .unwrap()
            .unwrap()
            .as_bytes(),
        b"value"
    );
    protocol.fail_equal.store(1, Ordering::SeqCst);
    let error = match cache.lookup_structured(&key_two) {
        Err(error) => error,
        Ok(_) => panic!("weak equality should fail"),
    };
    assert_eq!(error, CacheError::Callback("weak equality rejected".into()));
    drop(key_one);
    drop(weak_one);
    assert!(cache.lookup_structured(&key_two).unwrap().is_none());
}

#[test]
fn weak_cache_drop_cancels_owner_watchers() {
    #[derive(Clone, Copy)]
    struct WeakProtocol;
    impl KeyProtocol for WeakProtocol {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            Ok(key.len() as u64)
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn structured_hash(&self, _key: &ObjectKeyInput<'_>) -> Result<u64, CacheError> {
            Ok(1)
        }
        fn weak_hash(&self, _keys: &[&[u8]]) -> Result<u64, CacheError> {
            Ok(1)
        }
    }
    let weak = jaxlib::cache::CacheObject::new(b"weak".to_vec());
    {
        let cache = WeakLruCache::with_protocol(WeakProtocol, 8, 1).unwrap();
        let key = jaxlib::cache::WeakStructuredCacheKey::new(
            vec![weak.clone()],
            jaxlib::cache::StructuredCacheKey::new(
                jaxlib::cache::CacheObject::new(b"context".to_vec()),
                vec![],
                vec![],
                None,
            ),
        );
        cache
            .insert_structured(&key, &CacheValue::new(b"value".to_vec()))
            .unwrap();
    }
    drop(weak);
}

#[test]
fn weak_cache_reentrant_clear_keeps_comparison_keys_alive() {
    struct ReentrantState {
        cache: Mutex<Option<Weak<WeakLruCache<ReentrantProtocol>>>>,
        clears: AtomicUsize,
    }
    #[derive(Clone)]
    struct ReentrantProtocol {
        state: Arc<ReentrantState>,
    }
    impl KeyProtocol for ReentrantProtocol {
        fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            Ok(left == right)
        }
        fn structured_hash(&self, key: &ObjectKeyInput<'_>) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key.context, &mut hasher);
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn weak_hash(&self, keys: &[&[u8]]) -> Result<u64, CacheError> {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            for key in keys {
                std::hash::Hash::hash(key, &mut hasher);
            }
            Ok(std::hash::Hasher::finish(&hasher))
        }
        fn weak_equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
            if self.state.clears.fetch_add(1, Ordering::SeqCst) == 0
                && let Some(cache) = self
                    .state
                    .cache
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(Weak::upgrade)
            {
                cache.clear().unwrap();
            }
            Ok(left == right)
        }
    }

    let state = Arc::new(ReentrantState {
        cache: Mutex::new(None),
        clears: AtomicUsize::new(0),
    });
    let cache = Arc::new(
        WeakLruCache::with_protocol(
            ReentrantProtocol {
                state: Arc::clone(&state),
            },
            8,
            1,
        )
        .unwrap(),
    );
    *state.cache.lock().unwrap() = Some(Arc::downgrade(&cache));

    let key = |first: &[u8], second: &[u8]| {
        jaxlib::cache::WeakStructuredCacheKey::new(
            vec![
                jaxlib::cache::CacheObject::new(first.to_vec()),
                jaxlib::cache::CacheObject::new(second.to_vec()),
            ],
            jaxlib::cache::StructuredCacheKey::new(
                jaxlib::cache::CacheObject::new(b"context".to_vec()),
                vec![],
                vec![],
                None,
            ),
        )
    };
    let first = key(b"first", b"second");
    cache
        .insert_structured(&first, &CacheValue::new(b"value".to_vec()))
        .unwrap();
    let second = key(b"first", b"second");
    assert!(cache.lookup_structured(&second).unwrap().is_none());
    // The key has two weak tokens, so the equality callback runs once per
    // token; the first comparison clears the cache reentrantly and the second
    // must still have live comparison keys.
    assert_eq!(state.clears.load(Ordering::SeqCst), 2);
}
