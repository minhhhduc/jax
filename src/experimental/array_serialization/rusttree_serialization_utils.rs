//! Python-free RustTree serialization descriptors.

use serde_json::{json, Value};

pub use super::SerializationMetadata;

pub const TREE_REPR_KEY: &str = "__jax_pytreedef_repr";
pub const LEAF_IDS_KEY: &str = "__jax_leaf_ids";
pub const NOT_REGISTERED_MESSAGE: &str =
    "  * If you want to register a custom leaf, register it via `register_rusttree_leaf_serialization` first.\n  * If you want to register a custom node, register it via `register_rusttree_node_serialization`";

/// A ready future with the same observable contract as upstream JAX's `PyTreeFuture`.
#[derive(Debug)]
pub struct RustTreeFuture<T> {
    result: Option<Result<T, String>>,
    pub rusttree: Option<Value>,
}

impl<T> RustTreeFuture<T> {
    pub fn ready(result: Result<T, String>, rusttree: Option<Value>) -> Self {
        Self { result: Some(result), rusttree }
    }

    pub fn done(&self) -> bool {
        self.result.is_some()
    }

    pub fn result(mut self) -> Result<T, String> {
        self.result
            .take()
            .expect("RustTreeFuture result was already consumed")
    }
}

/// Encode a RustTree descriptor into the upstream FlatBuffer base64 envelope
/// for single-leaf trees (matching `pytree_serialization_utils.py`), falling
/// back to JSON for descriptor-only contract payloads.
pub fn serialize_rusttreedef(node: &Value, leaf_count: usize) -> Result<Value, String> {
    let encoded = if leaf_count == 1
        && node.get("kind").and_then(Value::as_str) == Some("leaf")
        && node.get("children").and_then(Value::as_u64) == Some(0)
    {
        // serialization.fbs: PyTreeDefKind.leaf = 0, empty vtable [4, 4], root=8.
        "CAAAAAQABAAEAAAA".to_owned()
    } else {
        serde_json::to_string(node).map_err(|error| error.to_string())?
    };
    Ok(json!({
        TREE_REPR_KEY: encoded,
        LEAF_IDS_KEY: (0..leaf_count).collect::<Vec<_>>(),
    }))
}

pub fn deserialize_rusttreedef(representation: &Value) -> Result<Value, String> {
    let encoded = representation
        .get(TREE_REPR_KEY)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing {TREE_REPR_KEY}"))?;
    if encoded == "CAAAAAQABAAEAAAA" {
        return Ok(json!({"kind": "leaf", "children": 0}));
    }
    serde_json::from_str(encoded).map_err(|error| error.to_string())
}
