//! Port of `jax/experimental/array_serialization/serialization.py`.
pub use super::SerializationMetadata;

use serde_json::Value;

const REMOTE_URL_PREFIXES: [&str; 2] = ["gs://", "s3://"];

/// Detect common remote TensorStore locations used by the checkpoint API.
pub fn is_remote_storage(spec: &Value) -> bool {
    if let Some(path) = spec.as_str() {
        return REMOTE_URL_PREFIXES
            .iter()
            .any(|prefix| path.starts_with(prefix));
    }
    let Some(object) = spec.as_object() else {
        return false;
    };
    for key in ["base", "kvstore"] {
        if let Some(nested) = object.get(key) {
            if is_remote_storage(nested) {
                return true;
            }
        }
    }
    matches!(
        object.get("driver").and_then(Value::as_str),
        Some("gcs" | "s3")
    )
}
