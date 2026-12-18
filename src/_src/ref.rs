//! Port of `jax/_src/ref.py` (`new_ref` mutable array reference wrapper).

use std::sync::{Arc, RwLock};

use crate::_src::core::{CoreIrError, MemorySpace, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Mutable array reference created by [`new_ref`] (source `core.Ref`).
#[derive(Clone, Debug)]
pub struct Ref<T> {
    value: Arc<RwLock<T>>,
    memory_space: Option<MemorySpace>,
    kind: Option<String>,
    pin: bool,
}

impl<T> Ref<T> {
    /// Return a clone of the current value stored in this reference.
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        self.value.read().expect("Ref lock poisoned").clone()
    }

    /// Replace the value stored in this reference.
    pub fn set(&self, new_val: T) {
        *self.value.write().expect("Ref lock poisoned") = new_val;
    }

    /// Return the optional memory space attribute.
    pub fn memory_space(&self) -> Option<MemorySpace> {
        self.memory_space
    }

    /// Return the optional rematerialization mutation-semantics kind.
    pub fn kind(&self) -> Option<&str> {
        self.kind.as_deref()
    }

    /// Return whether this ref is lowered to a pinned HLO buffer.
    pub fn pin(&self) -> bool {
        self.pin
    }
}

/// Create a mutable array reference with initial value `init_val`
/// (source `jax._src.ref.new_ref`).
///
/// `kind` supports only `None` or `Some("no_grad_no_remat")`.
pub fn new_ref<T>(
    init_val: T,
    memory_space: Option<MemorySpace>,
    kind: Option<&str>,
    pin: bool,
) -> Result<Ref<T>, CoreIrError> {
    if let Some(k) = kind
        && k != "no_grad_no_remat"
    {
        return Err(value_error(format!(
            "Unsupported ref kind: {k:?}; expected 'no_grad_no_remat' or None"
        )));
    }
    Ok(Ref {
        value: Arc::new(RwLock::new(init_val)),
        memory_space,
        kind: kind.map(str::to_owned),
        pin,
    })
}
