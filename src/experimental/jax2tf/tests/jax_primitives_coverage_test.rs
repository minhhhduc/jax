//! Primitive coverage documentation guards.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MODULE_NAME: &str = "jax_primitives_coverage_test";
pub const OUTPUT_ENVIRONMENT: &str = "JAX_OUTPUT_LIMITATIONS_DOC";

pub fn validate_doc_generation(enabled: bool, device: &str, x64_enabled: bool) -> Result<(), CoreIrError> {
    if !enabled {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::StopIteration,
            "Set JAX_OUTPUT_LIMITATIONS_DOC=1 to enable the generation of the documentation",
        )));
    }
    if device != "cpu" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "The documentation can be generated only on CPU",
        )));
    }
    if !x64_enabled {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "The documentation must be generated with JAX_ENABLE_X64=1",
        )));
    }
    Ok(())
}
