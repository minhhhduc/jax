use std::cell::RefCell;
use std::collections::HashMap;

use jax::_src::compilation_cache_interface::CacheInterface;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheError {
    Get,
    Put,
}

#[derive(Clone)]
struct MemoryCache {
    values: RefCell<HashMap<String, Vec<u8>>>,
    get_error: Option<CacheError>,
    put_error: Option<CacheError>,
}

impl MemoryCache {
    fn new() -> Self {
        Self {
            values: RefCell::new(HashMap::new()),
            get_error: None,
            put_error: None,
        }
    }

    fn failing_get() -> Self {
        Self {
            get_error: Some(CacheError::Get),
            ..Self::new()
        }
    }

    fn failing_put() -> Self {
        Self {
            put_error: Some(CacheError::Put),
            ..Self::new()
        }
    }
}

fn counted_cache(cache: &MemoryCache, evaluations: &mut usize) -> MemoryCache {
    *evaluations += 1;
    cache.clone()
}

fn counted_key(evaluations: &mut usize) -> &'static str {
    *evaluations += 1;
    "key"
}

fn counted_value(evaluations: &mut usize) -> &'static [u8] {
    *evaluations += 1;
    b"value"
}

impl CacheInterface for MemoryCache {
    type Error = CacheError;

    fn get(&self, key: &str) -> Result<Option<Vec<u8>>, Self::Error> {
        if let Some(error) = self.get_error {
            return Err(error);
        }
        Ok(self.values.borrow().get(key).cloned())
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<(), Self::Error> {
        if let Some(error) = self.put_error {
            return Err(error);
        }
        self.values
            .borrow_mut()
            .insert(key.to_owned(), value.to_vec());
        Ok(())
    }
}

#[test]
fn missing_and_present_entries_follow_the_cache_contract() {
    let cache = MemoryCache::new();

    assert_eq!(cache.get("missing"), Ok(None));
    cache.put("key", b"compiled bytes").unwrap();
    assert_eq!(cache.get("key"), Ok(Some(b"compiled bytes".to_vec())));
}

#[test]
fn cache_round_trips_empty_values_without_treating_them_as_missing() {
    let cache = MemoryCache::new();

    cache.put("empty", b"").unwrap();

    assert_eq!(cache.get("empty"), Ok(Some(Vec::new())));
    assert_eq!(cache.get("other"), Ok(None));
}

#[test]
fn cache_operations_propagate_their_own_errors() {
    assert_eq!(MemoryCache::failing_get().get("key"), Err(CacheError::Get));
    assert_eq!(
        MemoryCache::failing_put().put("key", b"value"),
        Err(CacheError::Put)
    );
}

#[test]
fn direct_and_macro_helpers_forward_each_argument_once() {
    let cache = MemoryCache::new();
    let mut evaluations = 0;
    let mut key = || {
        evaluations += 1;
        "key"
    };

    jax::_src::compilation_cache_interface::put(&cache, key(), b"value").unwrap();
    assert_eq!(jax::cache_get!(cache, key()), Ok(Some(b"value".to_vec())));
    assert_eq!(evaluations, 2);
}

#[test]
fn get_macro_evaluates_cache_and_key_expressions_once() {
    let cache = MemoryCache::new();
    cache.put("key", b"compiled bytes").unwrap();
    let mut cache_evaluations = 0;
    let mut key_evaluations = 0;

    assert_eq!(
        jax::cache_get!(
            counted_cache(&cache, &mut cache_evaluations),
            counted_key(&mut key_evaluations)
        ),
        Ok(Some(b"compiled bytes".to_vec()))
    );
    assert_eq!(cache_evaluations, 1);
    assert_eq!(key_evaluations, 1);
}

#[test]
fn get_macro_accepts_a_borrowed_cache_expression() {
    let cache = MemoryCache::new();
    cache.put("key", b"compiled bytes").unwrap();
    let mut key_evaluations = 0;

    assert_eq!(
        jax::cache_get!(&cache, counted_key(&mut key_evaluations)),
        Ok(Some(b"compiled bytes".to_vec()))
    );
    assert_eq!(key_evaluations, 1);
}

#[test]
fn get_macro_accepts_a_borrowed_cache_variable() {
    let cache = MemoryCache::new();
    cache.put("key", b"compiled bytes").unwrap();
    let borrowed: &MemoryCache = &cache;

    assert_eq!(
        jax::cache_get!(borrowed, "key"),
        Ok(Some(b"compiled bytes".to_vec()))
    );
}

#[test]
fn put_macro_evaluates_cache_key_and_value_expressions_once() {
    let cache = MemoryCache::new();
    let mut cache_evaluations = 0;
    let mut key_evaluations = 0;
    let mut value_evaluations = 0;

    jax::cache_put!(
        counted_cache(&cache, &mut cache_evaluations),
        counted_key(&mut key_evaluations),
        counted_value(&mut value_evaluations)
    )
    .unwrap();

    assert_eq!(cache_evaluations, 1);
    assert_eq!(key_evaluations, 1);
    assert_eq!(value_evaluations, 1);
}

#[test]
fn put_macro_accepts_a_borrowed_cache_expression() {
    let cache = MemoryCache::new();
    let mut key_evaluations = 0;
    let mut value_evaluations = 0;

    jax::cache_put!(
        &cache,
        counted_key(&mut key_evaluations),
        counted_value(&mut value_evaluations)
    )
    .unwrap();

    assert_eq!(cache.get("key"), Ok(Some(b"value".to_vec())));
    assert_eq!(key_evaluations, 1);
    assert_eq!(value_evaluations, 1);
}

#[test]
fn put_macro_accepts_a_borrowed_cache_variable() {
    let cache = MemoryCache::new();
    let borrowed: &MemoryCache = &cache;

    jax::cache_put!(borrowed, "key", b"value").unwrap();

    assert_eq!(cache.get("key"), Ok(Some(b"value".to_vec())));
}

#[test]
fn internal_facade_macros_forward_owned_and_borrowed_arguments_in_order() {
    let cache = MemoryCache::new();
    let mut order = Vec::new();

    jax::macros::_src::compilation_cache_interface::put!(
        {
            order.push("cache");
            cache.clone()
        },
        {
            order.push("key");
            "key"
        },
        {
            order.push("value");
            b"value".as_slice()
        }
    )
    .unwrap();
    assert_eq!(order, ["cache", "key", "value"]);

    order.clear();
    assert_eq!(
        jax::macros::_src::compilation_cache_interface::get!(
            {
                order.push("cache");
                &cache
            },
            {
                order.push("key");
                "missing"
            }
        ),
        Ok(None)
    );
    assert_eq!(order, ["cache", "key"]);
}

#[test]
fn internal_facade_macros_preserve_typed_errors() {
    assert_eq!(
        jax::macros::_src::compilation_cache_interface::get!(MemoryCache::failing_get(), "key"),
        Err(CacheError::Get)
    );
    assert_eq!(
        jax::macros::_src::compilation_cache_interface::put!(
            MemoryCache::failing_put(),
            "key",
            b"value"
        ),
        Err(CacheError::Put)
    );
}
