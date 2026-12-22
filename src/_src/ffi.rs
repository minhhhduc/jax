//! Port of `jax/_src/ffi.py` (XLA FFI call descriptors and target registry).

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

const ALLOWED_VMAP_METHODS: &[&str] = &[
    "sequential",
    "sequential_unrolled",
    "expand_dims",
    "broadcast_all",
    "legacy_vectorized",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfiCallOptions {
    pub target_name: String,
    pub has_side_effect: bool,
    pub vmap_method: Option<String>,
}

impl FfiCallOptions {
    pub fn new(target_name: impl Into<String>) -> Self {
        Self {
            target_name: target_name.into(),
            has_side_effect: false,
            vmap_method: None,
        }
    }

    pub fn set_vmap_method(&mut self, method: Option<&str>) -> Result<(), CoreIrError> {
        if let Some(method) = method {
            if !ALLOWED_VMAP_METHODS.contains(&method) {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "vmap_method must be on of the allowed methods {:?}, but got: {method}",
                        ALLOWED_VMAP_METHODS
                    ),
                )));
            }
        }
        self.vmap_method = method.map(str::to_owned);
        Ok(())
    }

    pub fn set_legacy_backend_config(
        &mut self,
        custom_call_api_version: i32,
        config: Option<String>,
    ) -> Result<(), CoreIrError> {
        if custom_call_api_version >= 4 && config.is_some() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "The use of the legacy_backend_config parameter requires custom_call_api_version < 4; got {custom_call_api_version}."
                ),
            )));
        }
        Ok(())
    }

    pub fn validate_layout_counts(
        &self,
        input_count: usize,
        output_count: usize,
        input_layout_count: Option<usize>,
        output_layout_count: Option<usize>,
    ) -> Result<(), CoreIrError> {
        if let Some(layout_count) = input_layout_count {
            if layout_count != input_count {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "The number of input arguments ({input_count}) must equal the number of input layouts ({layout_count})."
                    ),
                )));
            }
        }
        if let Some(layout_count) = output_layout_count {
            if layout_count != output_count {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "The number of outputs ({output_count}) must equal the number of output layouts ({layout_count})."
                    ),
                )));
            }
        }
        Ok(())
    }

    pub fn descriptor(
        self,
        input_count: usize,
        output_count: usize,
        input_layout_count: Option<usize>,
        output_layout_count: Option<usize>,
        aliases: Vec<(usize, usize)>,
    ) -> Result<FfiCallDescriptor, CoreIrError> {
        self.validate_layout_counts(
            input_count,
            output_count,
            input_layout_count,
            output_layout_count,
        )?;
        for (input, output) in &aliases {
            if *input >= input_count {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "input_output_aliases contains the mapping '{input}:{output}' with input index {input} outside the range [0, {input_count})."
                    ),
                )));
            }
            if *output >= output_count {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "input_output_aliases contains the mapping '{input}:{output}' with output index {output} outside the range [0, {output_count})."
                    ),
                )));
            }
        }
        Ok(FfiCallDescriptor {
            options: self,
            input_count,
            output_count,
            aliases,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfiCallDescriptor {
    pub options: FfiCallOptions,
    pub input_count: usize,
    pub output_count: usize,
    pub aliases: Vec<(usize, usize)>,
}

static REGISTERED_TARGETS: LazyLock<Mutex<HashMap<String, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub const DEFAULT_FFI_PLATFORM: &str = "cpu";

pub fn register_ffi_target(name: impl Into<String>, platform: impl Into<String>) {
    REGISTERED_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name.into(), platform.into());
}

pub fn register_ffi_target_default(name: impl Into<String>) {
    register_ffi_target(name, DEFAULT_FFI_PLATFORM);
}

pub fn lookup_ffi_target(name: &str) -> Option<String> {
    REGISTERED_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(name)
        .cloned()
}
