//! Port of `jax/_src/export/_export.py` (export options and version constants).

use std::fmt;

use crate::_src::core::{CoreIrError, ShapedArray, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub const MINIMUM_SUPPORTED_SERIALIZATION_VERSION: u32 = 9;
pub const MAXIMUM_SUPPORTED_SERIALIZATION_VERSION: u32 = 10;

/// Port of upstream `DisabledSafetyCheck`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DisabledSafetyCheck {
    impl_str: String,
}

impl DisabledSafetyCheck {
    pub fn platform() -> Self {
        Self {
            impl_str: "platform".to_owned(),
        }
    }

    pub fn custom_call(target_name: &str) -> Self {
        Self {
            impl_str: format!("custom_call:{target_name}"),
        }
    }

    pub fn is_custom_call(&self) -> Option<&str> {
        self.impl_str
            .strip_prefix("custom_call:")
            .filter(|s| !s.is_empty())
    }
}

impl fmt::Display for DisabledSafetyCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.impl_str)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportOptions {
    pub platforms: Vec<String>,
    pub has_side_effects: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            platforms: Vec::new(),
            has_side_effects: false,
        }
    }
}

/// Front-end descriptor for a lowered export.
///
/// Lowering and artifact interpretation stay at the native/provider boundary;
/// this value carries the source-visible metadata and validates it before handoff.
#[derive(Clone, Debug)]
pub struct Exported {
    pub fun_name: String,
    pub in_tree: String,
    pub in_avals: Vec<ShapedArray>,
    pub out_tree: String,
    pub out_avals: Vec<ShapedArray>,
    pub nr_devices: usize,
    pub platforms: Vec<String>,
    pub ordered_effects: Vec<String>,
    pub unordered_effects: Vec<String>,
    pub disabled_safety_checks: Vec<DisabledSafetyCheck>,
    pub mlir_module_serialized: Vec<u8>,
    pub calling_convention_version: u32,
    pub module_kept_var_idx: Vec<usize>,
    pub uses_global_constants: bool,
}

impl Exported {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if !(MINIMUM_SUPPORTED_SERIALIZATION_VERSION..=MAXIMUM_SUPPORTED_SERIALIZATION_VERSION)
            .contains(&self.calling_convention_version)
        {
            return Err(value_error(format!(
                "unsupported export calling convention version {}; expected [{MINIMUM_SUPPORTED_SERIALIZATION_VERSION}..={MAXIMUM_SUPPORTED_SERIALIZATION_VERSION}]",
                self.calling_convention_version
            )));
        }
        if self
            .module_kept_var_idx
            .iter()
            .any(|index| *index >= self.in_avals.len())
        {
            return Err(value_error(
                "module_kept_var_idx contains an input index outside in_avals",
            ));
        }
        if self.fun_name.is_empty() {
            return Err(value_error("export function name cannot be empty"));
        }
        Ok(())
    }

    /// Return the serialized VHLO bytes without attempting to interpret them.
    pub fn mlir_module_serialized(&self) -> Result<&[u8], CoreIrError> {
        self.validate()?;
        Ok(&self.mlir_module_serialized)
    }

    /// Native MLIR object construction remains an explicit provider seam.
    pub fn mlir_module(&self) -> Result<Vec<u8>, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "export.mlir_module native artifact provider",
        })
    }
}
