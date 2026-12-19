//! Port of `jax/_src/hijax.py` (high-level primitive metadata).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiPrimitiveSpec {
    pub name: String,
    pub has_effects: bool,
}

impl HiPrimitiveSpec {
    pub fn new(name: impl Into<String>, has_effects: bool) -> Self {
        Self {
            name: name.into(),
            has_effects,
        }
    }
}
