//! Contract registry for `jaxlib._xla` transform callbacks.

use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

pub type TransformCallback = Arc<dyn Any + Send + Sync + 'static>;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct TransformKey {
    c_api: usize,
    name: String,
    stage: i32,
}

#[derive(Default)]
pub struct TransformRegistry {
    callbacks: HashMap<TransformKey, TransformCallback>,
}

impl TransformRegistry {
    pub fn register<C>(&mut self, c_api: usize, name: &str, stage: i32, callback: C)
    where
        C: Any + Send + Sync + 'static,
    {
        self.callbacks.insert(
            TransformKey {
                c_api,
                name: name.to_owned(),
                stage,
            },
            Arc::new(callback),
        );
    }

    pub fn clear(&mut self, c_api: usize, name: &str, stage: i32) -> bool {
        self.callbacks
            .remove(&TransformKey {
                c_api,
                name: name.to_owned(),
                stage,
            })
            .is_some()
    }

    pub fn len(&self) -> usize {
        self.callbacks.len()
    }
}

fn global_registry() -> &'static Mutex<TransformRegistry> {
    static REGISTRY: OnceLock<Mutex<TransformRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(TransformRegistry::default()))
}

pub fn register_xla_transform<C>(name: &str, stage: i32, callback: C)
where
    C: Any + Send + Sync + 'static,
{
    global_registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .register(0, name, stage, callback);
}

pub fn clear_xla_transform(name: &str, stage: i32) -> bool {
    global_registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear(0, name, stage)
}

pub fn register_xla_transform_c_api<C>(
    c_api: *mut c_void,
    name: &str,
    stage: i32,
    callback: C,
)
where
    C: Any + Send + Sync + 'static,
{
    global_registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .register(c_api as usize, name, stage, callback);
}

pub fn clear_xla_transform_c_api(c_api: *mut c_void, name: &str, stage: i32) -> bool {
    global_registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear(c_api as usize, name, stage)
}

pub fn registered_transform_count() -> usize {
    global_registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .len()
}
