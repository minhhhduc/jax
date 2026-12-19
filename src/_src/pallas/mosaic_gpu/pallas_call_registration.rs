//! Source translation of `jax/_src/pallas/mosaic_gpu/pallas_call_registration.py`
//! (custom barrier validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Validates that `collective_id` is specified whenever `use_barrier_semaphore` is true.
pub fn validate_barrier_collective_id(
    use_barrier_semaphore: bool,
    collective_id: Option<usize>,
) -> Result<(), CoreIrError> {
    if use_barrier_semaphore && collective_id.is_none() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "collective_id has to be specified when using a custom barrier",
        )));
    }
    Ok(())
}
