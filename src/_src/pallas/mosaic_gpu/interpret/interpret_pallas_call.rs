//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/interpret_pallas_call.py`
//! (grid/mesh contract; the interpreter loop remains at the native boundary).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterpretMeshContract {
    pub grid: Vec<usize>,
    pub cluster: Vec<usize>,
    pub num_threads: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridExecutionContract {
    pub grid_dims: Vec<usize>,
    pub cluster_dims: Vec<usize>,
    pub num_threads: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationKeyAndValue {
    pub key: Vec<usize>,
    pub value_shape: Vec<usize>,
}

impl AllocationKeyAndValue {
    pub fn shape(&self) -> &[usize] {
        &self.value_shape
    }
}

fn checked_product(values: &[usize]) -> Result<usize, CoreIrError> {
    values.iter().try_fold(1usize, |product, value| {
        product.checked_mul(*value).ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "GPU interpret grid size exceeds usize",
            ))
        })
    })
}

pub fn get_grid_bounds(
    grid: &[Option<usize>],
    num_dynamic_grid_bounds: usize,
) -> Result<Vec<usize>, CoreIrError> {
    if num_dynamic_grid_bounds > 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Dynamic grid bounds not (yet) supported in GPU interpret mode.",
        )));
    }
    grid.iter()
        .map(|bound| {
            bound.ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "GPU interpret grid bounds must be integers",
                ))
            })
        })
        .collect()
}

pub fn validate_input_output_aliases(
    aliases: &[(usize, usize)],
    input_count: usize,
    output_count: usize,
) -> Result<(), CoreIrError> {
    for &(input, output) in aliases {
        if input >= input_count || output >= output_count {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Invalid input/output alias ({input}, {output})"),
            )));
        }
    }
    Ok(())
}

pub fn grid_size(grid: &[usize]) -> Result<usize, CoreIrError> {
    checked_product(grid)
}

/// Resolves the source grid/cluster/thread contract before allocation.
pub fn resolve_grid_and_cluster_dims(
    grid_mapping_grid: &[usize],
    num_dynamic_grid_bounds: usize,
    mesh: Option<&InterpretMeshContract>,
) -> Result<GridExecutionContract, CoreIrError> {
    if num_dynamic_grid_bounds > 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Dynamic grid bounds not (yet) supported in GPU interpret mode.",
        )));
    }
    let (grid_dims, cluster_dims, num_threads) = match mesh {
        None => (grid_mapping_grid.to_vec(), Vec::new(), 1),
        Some(mesh) => (
            mesh.grid.clone(),
            mesh.cluster.clone(),
            mesh.num_threads.unwrap_or(1),
        ),
    };
    validate_grid_and_cluster_dims(grid_mapping_grid, 0, &grid_dims, &cluster_dims, num_threads)?;
    Ok(GridExecutionContract {
        grid_dims,
        cluster_dims,
        num_threads,
    })
}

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
    let mapping_prod = checked_product(grid_mapping_grid)?;
    let mut reconstructed = Vec::with_capacity(grid_dims.len() + cluster_dims.len() + 1);
    reconstructed.extend_from_slice(grid_dims);
    reconstructed.extend_from_slice(cluster_dims);
    reconstructed.push(num_threads);
    let recon_prod = checked_product(&reconstructed)?;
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
