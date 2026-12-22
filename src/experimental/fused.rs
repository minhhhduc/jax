//! Port of `jax/experimental/fused.py` (fusion annotation metadata).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Upstream primitive name for `fused_p = core.Primitive('fused_call')`.
pub const FUSED_PRIMITIVE_NAME: &str = "fused_call";

/// Upstream `_fused_abstract_eval` memory-space zip check.
pub fn fused_abstract_eval_spaces(
    out_avals_len: usize,
    out_spaces: &[String],
) -> Result<Vec<String>, CoreIrError> {
    if out_avals_len != out_spaces.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "safe_zip length mismatch: {out_avals_len} out_avals vs {} out_spaces",
                out_spaces.len()
            ),
        )));
    }
    Ok(out_spaces.to_vec())
}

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

    /// Validates the `out_spaces` parameter at the primitive boundary.
    pub fn validate_for_outputs(&self, out_avals_len: usize) -> Result<Vec<String>, CoreIrError> {
        self.validate().map_err(|message| {
            CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
        })?;
        fused_abstract_eval_spaces(out_avals_len, &self.out_spaces)
    }
}
