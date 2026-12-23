//! Port of `jax/_src/ref.py` (`new_ref` mutable array reference wrapper).

use std::ops::AddAssign;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc, RwLock};

use crate::_src::core::{CoreIrError, MemorySpace, SourceError, SourceErrorClass};
use crate::_src::state::indexing::DimIndexerInput;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Mutable array reference created by [`new_ref`] (source `core.Ref`).
#[derive(Clone, Debug)]
pub struct Ref<T> {
    value: Arc<RwLock<T>>,
    alive: Arc<AtomicBool>,
    memory_space: Option<MemorySpace>,
    kind: Option<String>,
    pin: bool,
}

impl<T> Ref<T> {
    fn ensure_live(&self) -> Result<(), CoreIrError> {
        if self.alive.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(value_error("Reference has been invalidated"))
        }
    }

    /// Source-facing fallible read used by `jax.ref.get` and `freeze`.
    pub fn try_get(&self) -> Result<T, CoreIrError>
    where
        T: Clone,
    {
        self.ensure_live()?;
        Ok(self.value.read().expect("Ref lock poisoned").clone())
    }

    /// Return a clone of the current value stored in this reference.
    pub fn get(&self) -> T
    where
        T: Clone,
    {
        self.try_get().expect("Reference has been invalidated")
    }

    /// Source-facing fallible write used by `jax.ref.set`.
    pub fn try_set(&self, new_val: T) -> Result<(), CoreIrError> {
        self.ensure_live()?;
        *self.value.write().expect("Ref lock poisoned") = new_val;
        Ok(())
    }

    /// Replace the value stored in this reference.
    pub fn set(&self, new_val: T) {
        self.try_set(new_val).expect("Reference has been invalidated");
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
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
        alive: Arc::new(AtomicBool::new(true)),
        memory_space,
        kind: kind.map(str::to_owned),
        pin,
    })
}

fn require_full_index(idx: Option<&[DimIndexerInput]>) -> Result<(), CoreIrError> {
    if idx.is_some_and(|idx| !idx.is_empty()) {
        return Err(CoreIrError::UnsupportedProvider {
            operation: "indexed Ref operation",
        });
    }
    Ok(())
}

/// Read the full reference buffer. Indexed reads are lowered by state primitives.
pub fn get<T: Clone>(reference: &Ref<T>, idx: Option<&[DimIndexerInput]>) -> Result<T, CoreIrError> {
    require_full_index(idx)?;
    reference.try_get()
}

/// Replace the full reference buffer and return its previous value.
pub fn swap<T: Clone>(
    reference: &Ref<T>,
    idx: Option<&[DimIndexerInput]>,
    value: T,
) -> Result<T, CoreIrError> {
    require_full_index(idx)?;
    reference.ensure_live()?;
    let mut current = reference.value.write().expect("Ref lock poisoned");
    Ok(std::mem::replace(&mut *current, value))
}

/// Set the full reference buffer.
pub fn set<T>(
    reference: &Ref<T>,
    idx: Option<&[DimIndexerInput]>,
    value: T,
) -> Result<(), CoreIrError> {
    require_full_index(idx)?;
    reference.try_set(value)
}

/// Add to the full reference buffer in place.
pub fn addupdate<T: AddAssign>(
    reference: &Ref<T>,
    idx: Option<&[DimIndexerInput]>,
    value: T,
) -> Result<(), CoreIrError> {
    require_full_index(idx)?;
    reference.ensure_live()?;
    *reference.value.write().expect("Ref lock poisoned") += value;
    Ok(())
}

/// Invalidate a reference without returning its buffer.
pub fn free_ref<T>(reference: &Ref<T>) -> Result<(), CoreIrError> {
    reference.alive.store(false, Ordering::Release);
    Ok(())
}

/// Invalidate a reference and return its final full-buffer value.
pub fn freeze<T: Clone>(reference: &Ref<T>) -> Result<T, CoreIrError> {
    let value = reference.try_get()?;
    reference.alive.store(false, Ordering::Release);
    Ok(value)
}
