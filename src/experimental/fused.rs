//! Port of `jax/experimental/fused.py` (fusion annotation metadata).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedOptions {
    pub out_spaces: Vec<String>,
}

impl FusedOptions {
    pub fn new(out_spaces: Vec<String>) -> Self {
        Self { out_spaces }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.out_spaces.iter().any(|s| s.is_empty()) {
            return Err("out_spaces entries must be non-empty");
        }
        Ok(())
    }

    pub fn with_space(mut self, space: impl Into<String>) -> Self {
        self.out_spaces.push(space.into());
        self
    }

    pub fn output_count(&self) -> usize {
        self.out_spaces.len()
    }
}
