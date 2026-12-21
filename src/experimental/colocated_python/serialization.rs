//! Port of `jax/experimental/colocated_python/serialization.py`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{LazyLock, Mutex};

use crate::_src::core::{SourceError, SourceErrorClass};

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
