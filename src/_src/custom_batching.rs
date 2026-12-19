//! Port of `jax/_src/custom_batching.py` (custom vmap descriptor metadata).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomVmapOptions {
    pub name: String,
    pub nondiff_argnums: Vec<usize>,
}

impl CustomVmapOptions {
    pub fn new(name: impl Into<String>, nondiff_argnums: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            nondiff_argnums,
        }
    }
}
