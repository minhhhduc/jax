//! Source translation of `jax/_src/pallas/mosaic_gpu/pallas_call_registration.py`
//! (custom barrier validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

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

/// Validates the Mosaic GPU `mpmd_map` single-jaxpr contract.
pub fn validate_single_jaxpr(jaxpr_count: usize) -> Result<(), CoreIrError> {
    if jaxpr_count != 1 {
        return Err(not_implemented(
            "Lowering multiple mesh/function pairs is not supported by the Mosaic GPU backend",
        ));
    }
    Ok(())
}

/// Validates that external meshes are absent from the Mosaic GPU lowering.
pub fn validate_no_external_meshes(has_external_meshes: bool) -> Result<(), CoreIrError> {
    if has_external_meshes {
        return Err(not_implemented(
            "External meshes are not supported by the Mosaic GPU backend",
        ));
    }
    Ok(())
}

/// Validates that the selected mesh is the Mosaic GPU mesh implementation.
pub fn validate_gpu_mesh(is_gpu_mesh: bool, mesh_repr: &str) -> Result<(), CoreIrError> {
    if !is_gpu_mesh {
        return Err(not_implemented(format!(
            "Mesh {mesh_repr} is not supported by the Mosaic GPU backend"
        )));
    }
    Ok(())
}

/// Validates that `mpmd_map` carries only inputs followed by outputs.
pub fn validate_no_scratch_operands(
    jaxpr_invars: usize,
    args: usize,
    output_avals: usize,
) -> Result<(), CoreIrError> {
    if jaxpr_invars != args + output_avals {
        return Err(not_implemented(
            "Scratch operands are not supported by the Mosaic GPU mpmd_map lowering",
        ));
    }
    Ok(())
}
