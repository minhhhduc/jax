//! Port of `jax/experimental/colocated_python/func_backend.py`.

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};

use crate::_src::core::{SourceError, SourceErrorClass};

pub const BACKEND_KIND: &str = "func";

/// Temporarily stores opaque result handles from synchronous execution.
#[derive(Debug, Default)]
pub struct ResultStore {
    storage: Mutex<BTreeMap<u64, Vec<u64>>>,
}

impl ResultStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, uid: u64, output: impl IntoIterator<Item = u64>) -> Result<(), SourceError> {
        let mut storage = self.storage.lock().expect("result store mutex poisoned");
        if storage.contains_key(&uid) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("uid {uid} already exists"),
            ));
        }
        storage.insert(uid, output.into_iter().collect());
        Ok(())
    }

    pub fn pop(&self, uid: u64) -> Result<Vec<u64>, SourceError> {
        self.storage
            .lock()
            .expect("result store mutex poisoned")
            .remove(&uid)
            .ok_or_else(|| {
                SourceError::new(SourceErrorClass::ValueError, format!("uid {uid} does not exist"))
            })
    }

    pub fn clear(&self) {
        self.storage
            .lock()
            .expect("result store mutex poisoned")
            .clear();
    }

    pub fn contains(&self, uid: u64) -> bool {
        self.storage
            .lock()
            .expect("result store mutex poisoned")
            .contains_key(&uid)
    }

    pub fn len(&self) -> usize {
        self.storage
            .lock()
            .expect("result store mutex poisoned")
            .len()
    }
}

pub static SINGLETON_RESULT_STORE: LazyLock<ResultStore> = LazyLock::new(ResultStore::new);
