//! Port of `jax/experimental/source_mapper/`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceMapEntry {
    pub file: String,
    pub line: usize,
    pub column: usize,
}
