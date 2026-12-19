//! Port of `jax/_src/export/_export.py` (export options and version constants).

use std::fmt;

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
        self.impl_str.strip_prefix("custom_call:").filter(|s| !s.is_empty())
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
