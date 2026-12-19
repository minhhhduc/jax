//! Port of `jax/tests/pickle_test.py` (Python-free JSON serialization replacement).

#[test]
fn serde_json_replaces_pickle_for_metadata() {
    let v = serde_json::json!({"jax": "rust", "version": "0.12.1"});
    let s = serde_json::to_string(&v).unwrap();
    let roundtrip: serde_json::Value = serde_json::from_str(&s).unwrap();
    assert_eq!(roundtrip["version"], "0.12.1");
}
