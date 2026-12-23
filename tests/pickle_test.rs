//! Port of `jax/tests/pickle_test.py` (Python-free JSON serialization replacement).

use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::pickle_util::{PickleError, PickleProvider, dumps, loads, set_pickle_provider};

#[test]
fn serde_json_replaces_pickle_for_metadata() {
    let v = serde_json::json!({"jax": "rust", "version": "0.12.1"});
    let s = serde_json::to_string(&v).unwrap();
    let roundtrip: serde_json::Value = serde_json::from_str(&s).unwrap();
    assert_eq!(roundtrip["version"], "0.12.1");
}

struct StringPickleProvider;

impl PickleProvider for StringPickleProvider {
    fn dumps(&self, value: &CoreIrValue) -> Result<Vec<u8>, PickleError> {
        let value = value.downcast_ref::<String>().ok_or_else(|| {
            PickleError::Provider("string provider received an unsupported value".into())
        })?;
        Ok(format!("string:{value}").into_bytes())
    }

    fn loads(&self, data: &[u8]) -> Result<CoreIrValue, PickleError> {
        let value = std::str::from_utf8(data)
            .ok()
            .and_then(|value| value.strip_prefix("string:"))
            .ok_or_else(|| PickleError::Provider("invalid string payload".into()))?;
        Ok(Arc::new(value.to_owned()))
    }
}

#[test]
fn pickle_contract_forwards_to_installed_runtime_provider() {
    let value: CoreIrValue = Arc::new(String::from("callback"));
    assert_eq!(dumps(&value).unwrap_err(), PickleError::MissingCloudpickle);

    set_pickle_provider(Some(Arc::new(StringPickleProvider)));
    let encoded = dumps(&value).unwrap();
    assert_eq!(encoded, b"string:callback");
    let decoded = loads(&encoded).unwrap();
    assert_eq!(decoded.downcast_ref::<String>().unwrap(), "callback");
    set_pickle_provider(None);
}
