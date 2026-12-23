//! Port of `jax/experimental/colocated_python/serialization.py`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{LazyLock, Mutex};

use crate::_src::core::{SourceError, SourceErrorClass};
use super::func::ArraySpec;

pub use crate::experimental::array_serialization::SerializationMetadata;

/// Serialization action for an object seen in the current call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommonObjectHandle {
    New(usize),
    Existing(usize),
}

/// Per-thread state used to avoid serializing equal captured objects twice.
#[derive(Debug, Default)]
pub struct CommonObjectState {
    common_obj_index: BTreeMap<String, usize>,
    common_obj: Vec<String>,
}

impl CommonObjectState {
    /// Return a new handle on first sight and a reference handle thereafter.
    pub fn reduce_key(&mut self, key: impl Into<String>) -> CommonObjectHandle {
        let key = key.into();
        if let Some(&id) = self.common_obj_index.get(&key) {
            return CommonObjectHandle::Existing(id);
        }
        let id = self.common_obj_index.len();
        self.common_obj_index.insert(key, id);
        CommonObjectHandle::New(id)
    }

    /// Record the object reconstructed for a new common-object handle.
    pub fn remember_new(&mut self, id: usize, value: impl Into<String>) -> Result<(), SourceError> {
        if self.common_obj.len() != id {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!(
                    "Expected {id} common objects, but got {}. This can happen if serialization and deserialization of objects happened in different orders.",
                    self.common_obj.len()
                ),
            ));
        }
        self.common_obj.push(value.into());
        Ok(())
    }

    /// Resolve an already reconstructed common object.
    pub fn existing(&self, id: usize) -> Result<&str, SourceError> {
        self.common_obj.get(id).map(String::as_str).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::IndexError,
                format!("common object index {id} is out of range"),
            )
        })
    }
}

thread_local! {
    static COMMON_OBJECT_STATE: RefCell<CommonObjectState> =
        RefCell::new(CommonObjectState::default());
}

fn with_fresh_common_object_state<T>(f: impl FnOnce(&mut CommonObjectState) -> T) -> T {
    COMMON_OBJECT_STATE.with(|slot| {
        let previous = slot.replace(CommonObjectState::default());
        let result = catch_unwind(AssertUnwindSafe(|| f(&mut slot.borrow_mut())));
        slot.replace(previous);
        match result {
            Ok(value) => value,
            Err(payload) => resume_unwind(payload),
        }
    })
}

/// Run one serialization pass with a fresh thread-local common-object table.
pub fn with_serialization_state<T>(f: impl FnOnce(&mut CommonObjectState) -> T) -> T {
    with_fresh_common_object_state(f)
}

/// Run one deserialization pass with a fresh thread-local common-object table.
pub fn with_deserialization_state<T>(f: impl FnOnce(&mut CommonObjectState) -> T) -> T {
    with_fresh_common_object_state(f)
}

static DESERIALIZE_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// Serialize deserialization passes, matching the source reentrant lock's role.
pub fn with_deserialization_lock<T>(f: impl FnOnce() -> T) -> T {
    let _guard = DESERIALIZE_LOCK
        .lock()
        .expect("colocated serialization lock poisoned");
    f()
}

/// Validate and resolve a device ID against the CPU device inventory.
pub fn lookup_cpu_device_id(
    cpu_device_ids: &std::collections::BTreeSet<u64>,
    device_id: u64,
) -> Result<u64, SourceError> {
    cpu_device_ids.get(&device_id).copied().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Invalid device ID {device_id}. Device list must contain only CPU devices."
            ),
        )
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerializedSpecEnvelope {
    pub treedef_nodes: usize,
    pub specs: Vec<ArraySpec>,
    pub device_ids: Vec<u64>,
}

/// Encode the ephemeral output-spec payload sent through the native boundary.
/// This is a JSON contract, not a replacement for Python cloudpickle.
pub fn serialize_specs_contract(
    treedef_nodes: usize,
    specs: &[ArraySpec],
    device_ids: &[u64],
) -> Result<Vec<u8>, SourceError> {
    if device_ids.is_empty() {
        return Err(value_error("serialized specs require at least one device"));
    }
    for spec in specs {
        spec.validate()?;
    }
    serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "treedef_nodes": treedef_nodes,
        "specs": specs.iter().map(|spec| serde_json::json!({
            "shape": spec.shape,
            "dtype": spec.dtype,
            "device_ids": spec.device_ids,
        })).collect::<Vec<_>>(),
        "device_ids": device_ids,
    }))
    .map_err(|error| value_error(format!("failed to serialize colocated specs: {error}")))
}

pub fn deserialize_specs_contract(bytes: &[u8]) -> Result<SerializedSpecEnvelope, SourceError> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| value_error(format!("invalid colocated specs payload: {error}")))?;
    if value.get("version").and_then(serde_json::Value::as_u64) != Some(1) {
        return Err(value_error("unsupported colocated specs payload version"));
    }
    let treedef_nodes = value
        .get("treedef_nodes")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| value_error("colocated specs payload has no treedef_nodes"))?
        as usize;
    let device_ids = parse_u64_list(value.get("device_ids"), "device_ids")?;
    if device_ids.is_empty() {
        return Err(value_error("serialized specs require at least one device"));
    }
    let specs = value
        .get("specs")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| value_error("colocated specs payload has no specs"))?
        .iter()
        .map(|spec| {
            let shape = spec
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| value_error("serialized spec has no shape"))?
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .map(|dim| dim as usize)
                        .ok_or_else(|| value_error("serialized spec shape must be integers"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let dtype = spec
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| value_error("serialized spec has no dtype"))?;
            let spec_device_ids = parse_u64_list(spec.get("device_ids"), "device_ids")?;
            let result = ArraySpec::new(shape, dtype, spec_device_ids);
            result.validate()?;
            Ok(result)
        })
        .collect::<Result<Vec<_>, SourceError>>()?;
    Ok(SerializedSpecEnvelope {
        treedef_nodes,
        specs,
        device_ids,
    })
}

fn parse_u64_list(value: Option<&serde_json::Value>, name: &str) -> Result<Vec<u64>, SourceError> {
    value
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| value_error(format!("serialized spec has no {name}")))?
        .iter()
        .map(|item| {
            item.as_u64()
                .ok_or_else(|| value_error(format!("serialized spec {name} must be integers")))
        })
        .collect()
}

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}
