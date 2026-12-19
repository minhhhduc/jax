//! Port of `jax/experimental/array_serialization/`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerializationMetadata {
    pub path: String,
    pub shape: Vec<usize>,
    pub dtype: String,
}
