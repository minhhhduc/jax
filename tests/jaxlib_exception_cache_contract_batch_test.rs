use jaxlib::_jax::runtime_error::JaxRuntimeError;
use jaxlib::test_exceptions;
use jaxlib::weakref_lru_cache::{
    strong_lru_cache, weak_key_weak_value_cache, weak_value_interner, weakref_lru_cache,
};

#[test]
fn exception_contract_preserves_native_codes_and_messages() {
    let status = test_exceptions::returns_status().unwrap_err();
    assert_eq!(status.error_code(), 3);
    assert_eq!(status.error_code_string(), "INVALID_ARGUMENT");
    assert_eq!(status.error_message(), "we are testing a status");
    assert_eq!(status.to_string(), "we are testing a status");

    let string_error = test_exceptions::throws_string().unwrap_err();
    assert_eq!(string_error.error_code(), 2);
    assert_eq!(string_error.error_code_string(), "UNKNOWN");
    assert_eq!(string_error.error_message(), "we are testing a string");
}

#[test]
fn interner_and_weak_value_contract_reuses_stable_values() {
    let mut interner = weak_value_interner();
    assert_eq!(interner.call(b"key"), b"key");
    assert_eq!(interner.call(b"key"), b"key");
    assert_eq!(interner.call(b"other"), b"other");

    let mut cache = weak_key_weak_value_cache();
    assert_eq!(cache.call(b"key", b"value"), b"value");
    assert_eq!(cache.call(b"key", b"replacement"), b"value");

    let error = JaxRuntimeError::new("contract", 9);
    assert_eq!(error.error_code_string(), "FAILED_PRECONDITION");
}

#[test]
fn lru_contract_matches_source_hit_miss_and_eviction_rules() {
    let mut weak = weakref_lru_cache(Some(2)).unwrap();
    assert_eq!(weak.call(b"a", b"1"), b"1");
    assert_eq!(weak.call(b"b", b"2"), b"2");
    assert_eq!(weak.call(b"c", b"3"), b"3");
    assert_eq!(weak.call(b"b", b"replacement"), b"2");
    assert_eq!(weak.cache_info().misses(), 3);
    assert_eq!(weak.cache_info().hits(), 1);
    weak.evict_weakref(b"b");
    assert!(!weak.cache_keys().iter().any(|key| key == b"b"));

    let mut strong = strong_lru_cache(Some(2)).unwrap();
    assert_eq!(strong.call(b"x", b"1"), b"1");
    assert_eq!(strong.call(b"x", b"ignored"), b"1");
    strong.cache_clear();
    assert_eq!(strong.cache_info().currsize(), 0);
}
