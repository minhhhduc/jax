//! Port of `jax/experimental/colocated_python/obj.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::_src::core::{SourceError, SourceErrorClass};

pub use super::ColocatedSpec;

/// Controller-side instance registry used to track the devices touched by a
/// lazily materialized colocated object.
#[derive(Debug)]
pub struct InstanceRegistry {
    next_id: AtomicU64,
    storage: Mutex<BTreeMap<u64, BTreeSet<u64>>>,
}

impl Default for InstanceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl InstanceRegistry {
    pub fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            storage: Mutex::new(BTreeMap::new()),
        }
    }

    /// Allocate a unique controller-side instance ID.
    pub fn new_instance(&self) -> u64 {
        let uid = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.storage
            .lock()
            .expect("colocated instance registry lock poisoned")
            .insert(uid, BTreeSet::new());
        uid
    }

    /// Union the devices observed by a call into the instance state.
    pub fn update_devices(
        &self,
        uid: u64,
        devices: impl IntoIterator<Item = u64>,
    ) -> Result<(), SourceError> {
        let mut storage = self
            .storage
            .lock()
            .expect("colocated instance registry lock poisoned");
        let device_set = storage.get_mut(&uid).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::KeyError,
                format!("unknown colocated Python instance {uid}"),
            )
        })?;
        device_set.extend(devices);
        Ok(())
    }

    /// Remove an instance and return the devices on which it was observed.
    pub fn pop_instance(&self, uid: u64) -> Result<BTreeSet<u64>, SourceError> {
        self.storage
            .lock()
            .expect("colocated instance registry lock poisoned")
            .remove(&uid)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::KeyError,
                    format!("unknown colocated Python instance {uid}"),
                )
            })
    }

    /// Clear cached instance state, matching the registered cache clear hook.
    pub fn cache_clear(&self) {
        self.storage
            .lock()
            .expect("colocated instance registry lock poisoned")
            .clear();
    }

    pub fn devices(&self, uid: u64) -> Result<BTreeSet<u64>, SourceError> {
        self.storage
            .lock()
            .expect("colocated instance registry lock poisoned")
            .get(&uid)
            .cloned()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::KeyError,
                    format!("unknown colocated Python instance {uid}"),
                )
            })
    }
}

pub static SINGLETON_INSTANCE_REGISTRY: LazyLock<InstanceRegistry> =
    LazyLock::new(InstanceRegistry::new);

pub fn update_instance_devices(
    uid: u64,
    devices: impl IntoIterator<Item = u64>,
) -> Result<(), SourceError> {
    SINGLETON_INSTANCE_REGISTRY.update_devices(uid, devices)
}
