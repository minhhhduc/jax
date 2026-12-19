//! Source translation of `jax/experimental/mosaic/gpu/dialect_lowering.py`
//! (`LoweringContext::check_collective`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "dialect_lowering";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoweringContextState {
    pub auto_barriers: bool,
    pub smem_requested_bytes: usize,
    pub is_collective_kernel: Option<bool>,
}

impl LoweringContextState {
    /// Checks that the collective attribute is consistent across operations.
    pub fn check_collective(&mut self, collective: Option<bool>) -> Result<(), CoreIrError> {
        let Some(c) = collective else {
            return Ok(());
        };
        match self.is_collective_kernel {
            None => {
                self.is_collective_kernel = Some(c);
                Ok(())
            }
            Some(prev) if prev == c => Ok(()),
            Some(_) => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Collective attributes are inconsistent across operations in the kernel.",
            ))),
        }
    }
}
