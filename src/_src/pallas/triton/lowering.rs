//! Source translation of `jax/_src/pallas/triton/lowering.py`
//! (`BlockInfo` and `LoweringResult` descriptors).

/// Metadata describing a lowered Triton block operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    pub full_shape: Vec<usize>,
    pub start_indices_alignment: Vec<usize>,
    pub block_shape: Vec<Option<usize>>,
}

/// Summary descriptor returned by Triton lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringResult {
    pub name: String,
    pub grid: (usize, usize, usize),
    pub num_warps: usize,
    pub num_stages: usize,
}

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::core::{BlockDim, GridMapping};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `_get_index_alignment`: per-dimension index alignment.
pub fn get_index_alignment(block_shape: &[BlockDim]) -> Result<Vec<usize>, CoreIrError> {
    block_shape
        .iter()
        .map(|dim| match dim {
            BlockDim::Squeezed => Ok(1),
            BlockDim::Element { .. } => Ok(1),
            BlockDim::Blocked(block_size) => Ok(*block_size),
            other => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::Exception,
                format!("Unsupported block dim type: {other:?}"),
            ))),
        })
        .collect()
}

/// The launch grid after `_process_grid_to_3d_grid`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Triton3DGrid {
    /// The grid dimensions in launch order (collapsed prefix + program ids).
    pub new_grid: Vec<usize>,
    /// The pallas grid dimension covered by each `new_grid` entry.
    pub launch_to_pallas: Vec<usize>,
    /// Original dimensions folded into the collapsed launch dimension.
    pub collapsed_pallas_dims: Vec<usize>,
    /// Original dimensions represented by individual program ids.
    pub program_id_pallas_dims: Vec<usize>,
}

/// Validates the frontend restrictions enforced before native Triton lowering.
pub fn validate_lowering_args(
    num_dynamic_grid_bounds: usize,
    num_index_operands: usize,
    num_scratch_operands: usize,
) -> Result<(), CoreIrError> {
    if num_dynamic_grid_bounds != 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "dynamic grid bounds not supported in the Triton backend",
        )));
    }
    if num_index_operands != 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "scalar prefetch not implemented in the Triton backend",
        )));
    }
    if num_scratch_operands != 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "scratch memory not implemented in the Triton backend",
        )));
    }
    Ok(())
}

/// Source `_process_grid_to_3d_grid` (static-grid part; program-id values are a
/// boundary).
pub fn process_grid_to_3d_grid(grid_mapping: &GridMapping) -> Result<Triton3DGrid, CoreIrError> {
    const CUDA_YZ_LIMIT: usize = (1 << 16) - 1;
    let grid = grid_mapping.static_grid()?;

    let mut launch_grid: Vec<usize> = Vec::new();
    let mut launch_to_pallas: Vec<usize> = Vec::new();
    // Preserve grid order provided to pallas_call.
    for (i, &size) in grid.iter().enumerate() {
        if !grid_mapping.vmapped_dims.contains(&i) {
            launch_grid.push(size);
            launch_to_pallas.push(i);
        }
    }
    // For mapped dims, iterate from inner to outer.
    for &dim in grid_mapping.vmapped_dims.iter().rev() {
        launch_grid.push(grid[dim]);
        launch_to_pallas.push(dim);
    }

    let mut num_collapse = launch_grid.len().saturating_sub(2);
    if num_collapse + 1 < launch_grid.len() && launch_grid[num_collapse + 1] > CUDA_YZ_LIMIT {
        num_collapse += 2;
    } else if num_collapse < launch_grid.len() && launch_grid[num_collapse] > CUDA_YZ_LIMIT {
        num_collapse += 1;
    }

    let collapse_dims = &launch_grid[..num_collapse];
    let prog_id_dims = &launch_grid[num_collapse..];
    let collapsed_pallas_dims = launch_to_pallas[..num_collapse].to_vec();
    let program_id_pallas_dims = launch_to_pallas[num_collapse..].to_vec();
    let mut new_grid = Vec::with_capacity(prog_id_dims.len() + 1);
    let mut dims = Vec::with_capacity(prog_id_dims.len() + 1);
    if !collapse_dims.is_empty() {
        let collapsed = collapse_dims.iter().try_fold(1usize, |size, &dim| {
            size.checked_mul(dim).ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::AssertionError,
                    "Cannot fix pallas kernel launch grid within CUDA limits",
                ))
            })
        })?;
        if collapsed >= (1usize << 31) - 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "Cannot fix pallas kernel launch grid within CUDA limits",
            )));
        }
        new_grid.push(collapsed);
        dims.push(launch_to_pallas[0]);
    }
    new_grid.extend_from_slice(prog_id_dims);
    dims.extend_from_slice(&launch_to_pallas[num_collapse..]);
    Ok(Triton3DGrid {
        new_grid,
        launch_to_pallas: dims,
        collapsed_pallas_dims,
        program_id_pallas_dims,
    })
}

/// Source `_check_tensor_size`: shapes must have a power-of-two element count.
pub fn check_tensor_size(shape: &[Option<usize>]) -> Result<(), CoreIrError> {
    let size = shape.iter().try_fold(1usize, |size, dim| {
        size.checked_mul(dim.unwrap_or(1))
            .ok_or_else(|| value_error("array size overflow"))
    })?;
    // Python `size & (size - 1) == 0` accepts 0 as a power of two.
    let power_of_2 = size == 0 || size.is_power_of_two();
    if !power_of_2 {
        return Err(value_error(format!(
            "The Pallas Triton lowering currently requires that all operations have array arguments and results whose size is a power of 2. Encountered an array of shape {shape:?}"
        )));
    }
    Ok(())
}
