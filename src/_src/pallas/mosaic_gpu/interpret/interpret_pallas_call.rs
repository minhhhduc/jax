//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/interpret_pallas_call.py`
//! (`validate_grid_and_cluster_dims`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Matches `_get_grid_and_cluster_dims_and_num_threads` bounds/size validation.
pub fn validate_grid_and_cluster_dims(
    grid_mapping_grid: &[usize],
    num_dynamic_grid_bounds: usize,
    grid_dims: &[usize],
    cluster_dims: &[usize],
    num_threads: usize,
) -> Result<(), CoreIrError> {
    if num_dynamic_grid_bounds > 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Dynamic grid bounds not (yet) supported in GPU interpret mode.",
        )));
    }
    let mapping_prod: usize = grid_mapping_grid.iter().product();
    let mut reconstructed = Vec::with_capacity(grid_dims.len() + cluster_dims.len() + 1);
    reconstructed.extend_from_slice(grid_dims);
    reconstructed.extend_from_slice(cluster_dims);
    reconstructed.push(num_threads);
    let recon_prod: usize = reconstructed.iter().product();
    if mapping_prod != recon_prod {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!(
                "Invalid grid {grid_mapping_grid:?} in grid_mapping: expected grid to have the same size as {reconstructed:?}"
            ),
        )));
    }
    Ok(())
}
