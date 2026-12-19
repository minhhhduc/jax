//! Port of `jax/experimental/jax2tf/` (conversion options).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConvertOptions {
    pub polymorphic_shapes: Vec<String>,
    pub enable_xla: bool,
    pub native_serialization: bool,
}

impl ConvertOptions {
    pub fn with_native_serialization(mut self, enabled: bool) -> Self {
        self.native_serialization = enabled;
        self
    }

    pub fn with_enable_xla(mut self, enabled: bool) -> Self {
        self.enable_xla = enabled;
        self
    }
}
