//! Port of `jax/_src/export/_export.py` (export options and version constants).

pub const MINIMUM_SUPPORTED_SERIALIZATION_VERSION: u32 = 9;
pub const MAXIMUM_SUPPORTED_SERIALIZATION_VERSION: u32 = 10;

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
