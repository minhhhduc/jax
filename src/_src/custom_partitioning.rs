//! Port of `jax/_src/custom_partitioning.py` (custom partitioning metadata).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomPartitioningOptions {
    pub name: String,
    pub static_argnums: Vec<usize>,
}

impl CustomPartitioningOptions {
    pub fn new(name: impl Into<String>, static_argnums: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            static_argnums,
        }
    }
}
