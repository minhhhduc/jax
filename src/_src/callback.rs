//! Port of `jax/_src/callback.py` (pure/io callback options).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, ShapeDtypeStruct, SourceError, SourceErrorClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallbackKind {
    Pure,
    Io,
    Debug,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallbackSpec {
    pub kind: CallbackKind,
    pub ordered: bool,
    pub vmap_method: Option<String>,
}

impl CallbackSpec {
    pub fn pure(vmap_method: Option<String>) -> Self {
        Self {
            kind: CallbackKind::Pure,
            ordered: false,
            vmap_method,
        }
    }

    pub fn io(ordered: bool, vmap_method: Option<String>) -> Self {
        Self {
            kind: CallbackKind::Io,
            ordered,
            vmap_method,
        }
    }

    pub fn debug() -> Self {
        Self {
            kind: CallbackKind::Debug,
            ordered: false,
            vmap_method: None,
        }
    }

    pub fn validate_vmap_method(method: Option<&str>) -> Result<(), CoreIrError> {
        const ALLOWED: &[&str] = &[
            "sequential",
            "sequential_unrolled",
            "expand_dims",
            "broadcast_all",
            "legacy_vectorized",
        ];
        if method.is_some_and(|value| !ALLOWED.contains(&value)) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "vmap_method must be on of the allowed methods ['sequential', 'sequential_unrolled', 'expand_dims', 'broadcast_all', 'legacy_vectorized', None], but got: {}",
                    method.unwrap_or("None")
                ),
            )));
        }
        Ok(())
    }
}

pub type HostCallback =
    Arc<dyn Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> + Send + Sync>;

/// Frontend descriptor passed to the native callback/lowering provider.
#[derive(Clone)]
pub struct CallbackDescriptor {
    pub spec: CallbackSpec,
    pub result_shape_dtypes: Vec<ShapeDtypeStruct>,
    callback: HostCallback,
}

impl CallbackDescriptor {
    pub fn invoke(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let values = (self.callback)(args)?;
        if values.len() != self.result_shape_dtypes.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!(
                    "Mismatched number of outputs from callback. Expected: {}, Actual: {}",
                    self.result_shape_dtypes.len(),
                    values.len()
                ),
            )));
        }
        Ok(values)
    }

    pub fn result_shape_dtypes(&self) -> &[ShapeDtypeStruct] {
        &self.result_shape_dtypes
    }
}

fn callback_value_error(message: &'static str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub fn pure_callback_jvp_error() -> CoreIrError {
    callback_value_error(
        "Pure callbacks do not support JVP. Please use `jax.custom_jvp` to use callbacks while taking gradients.",
    )
}

pub fn pure_callback_transpose_error() -> CoreIrError {
    callback_value_error(
        "Pure callbacks do not support transpose. Please use `jax.custom_vjp` to use callbacks while taking gradients.",
    )
}

pub fn io_callback_jvp_error() -> CoreIrError {
    callback_value_error("IO callbacks do not support JVP.")
}

pub fn io_callback_transpose_error() -> CoreIrError {
    callback_value_error("IO callbacks do not support transpose.")
}

pub fn validate_io_callback_vmap(ordered: bool) -> Result<(), CoreIrError> {
    if ordered {
        return Err(callback_value_error("Cannot `vmap` ordered IO callback."));
    }
    Ok(())
}

pub fn pure_callback(
    callback: HostCallback,
    result_shape_dtypes: Vec<ShapeDtypeStruct>,
    vmap_method: Option<String>,
) -> Result<CallbackDescriptor, CoreIrError> {
    CallbackSpec::validate_vmap_method(vmap_method.as_deref())?;
    Ok(CallbackDescriptor {
        spec: CallbackSpec::pure(vmap_method),
        result_shape_dtypes,
        callback,
    })
}

pub fn io_callback(
    callback: HostCallback,
    result_shape_dtypes: Vec<ShapeDtypeStruct>,
    ordered: bool,
) -> CallbackDescriptor {
    CallbackDescriptor {
        spec: CallbackSpec::io(ordered, None),
        result_shape_dtypes,
        callback,
    }
}

/// Frontend descriptor for `debug.callback`, which has no result avals.
pub fn debug_callback(callback: HostCallback) -> CallbackDescriptor {
    CallbackDescriptor {
        spec: CallbackSpec::debug(),
        result_shape_dtypes: Vec::new(),
        callback,
    }
}
