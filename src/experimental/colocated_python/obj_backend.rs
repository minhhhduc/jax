//! Port of `jax/experimental/colocated_python/obj_backend.py`.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, LazyLock, Mutex, Weak};

use crate::_src::core::{SourceError, SourceErrorClass};

pub const BACKEND_KIND: &str = "obj";

enum ConsumableState<T: ?Sized> {
    Strong(Arc<T>),
    Weak(Weak<T>),
    Expired,
}

/// Strongly holds an object until the first consume, then keeps only a weak ref.
pub struct ConsumableRef<T: ?Sized> {
    state: Mutex<ConsumableState<T>>,
}

impl<T> ConsumableRef<T> {
    pub fn new(value: T) -> Self {
        Self {
            state: Mutex::new(ConsumableState::Strong(Arc::new(value))),
        }
    }
}

impl<T: ?Sized> ConsumableRef<T> {
    pub fn from_arc(value: Arc<T>) -> Self {
        Self {
            state: Mutex::new(ConsumableState::Strong(value)),
        }
    }

    pub fn expired() -> Self {
        Self {
            state: Mutex::new(ConsumableState::Expired),
        }
    }

    pub fn is_expired(&self) -> bool {
        matches!(
            &*self.state.lock().expect("consumable ref mutex poisoned"),
            ConsumableState::Expired
        )
    }

    /// Consume the strong reference once, or upgrade the surviving weak ref.
    pub fn consume(&self) -> Option<Arc<T>> {
        let mut state = self.state.lock().expect("consumable ref mutex poisoned");
        match &*state {
            ConsumableState::Strong(value) => {
                let value = value.clone();
                *state = ConsumableState::Weak(Arc::downgrade(&value));
                Some(value)
            }
            ConsumableState::Weak(value) => match value.upgrade() {
                Some(value) => Some(value),
                None => {
                    *state = ConsumableState::Expired;
                    None
                }
            },
            ConsumableState::Expired => None,
        }
    }
}

#[derive(Clone)]
struct StoredSourceError {
    class: SourceErrorClass,
    message: String,
}

impl StoredSourceError {
    fn from_source(error: &SourceError) -> Self {
        Self {
            class: error.class(),
            message: error.message.clone(),
        }
    }

    fn into_source(self) -> SourceError {
        SourceError::new(self.class, self.message)
    }
}

enum ObjectState<T: ?Sized> {
    Initializing,
    Ready(Result<Arc<T>, StoredSourceError>),
}

/// Stores one object per UID and makes concurrent initializers wait for it.
pub struct ObjectStore<T: ?Sized> {
    lock: Mutex<BTreeMap<u64, ObjectState<T>>>,
    ready: Condvar,
}

impl<T: ?Sized> Default for ObjectStore<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ?Sized> ObjectStore<T> {
    pub fn new() -> Self {
        Self {
            lock: Mutex::new(BTreeMap::new()),
            ready: Condvar::new(),
        }
    }

    pub fn get_or_create<F>(&self, uid: u64, initializer: F) -> Result<Arc<T>, SourceError>
    where
        F: FnOnce() -> Result<Arc<T>, SourceError>,
    {
        let mut storage = self.lock.lock().expect("object store mutex poisoned");
        loop {
            let initializing = matches!(storage.get(&uid), Some(ObjectState::Initializing));
            if initializing {
                storage = self
                    .ready
                    .wait(storage)
                    .expect("object store mutex poisoned");
                continue;
            }
            if let Some(ObjectState::Ready(result)) = storage.get(&uid) {
                return match result {
                    Ok(value) => Ok(value.clone()),
                    Err(error) => Err(error.clone().into_source()),
                };
            }
            storage.insert(uid, ObjectState::Initializing);
            break;
        }
        drop(storage);

        let result = initializer();
        let cached = match &result {
            Ok(value) => Ok(value.clone()),
            Err(error) => Err(StoredSourceError::from_source(error)),
        };
        self.lock
            .lock()
            .expect("object store mutex poisoned")
            .insert(uid, ObjectState::Ready(cached));
        self.ready.notify_all();
        result
    }

    pub fn contains(&self, uid: u64) -> bool {
        self.lock
            .lock()
            .expect("object store mutex poisoned")
            .contains_key(&uid)
    }

    pub fn clear(&self) {
        self.lock
            .lock()
            .expect("object store mutex poisoned")
            .clear();
    }
}

pub type ErasedObject = dyn Any + Send + Sync;
pub static SINGLETON_OBJECT_STORE: LazyLock<ObjectStore<ErasedObject>> =
    LazyLock::new(ObjectStore::new);
