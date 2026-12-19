//! Port of `jax/experimental/jax2tf/`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConvertOptions {
    pub polymorphic_shapes: Vec<String>,
    pub enable_xla: bool,
    pub native_serialization: bool,
}
