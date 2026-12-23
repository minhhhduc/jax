//! Source translation of `jax/_src/pallas/mosaic_gpu/pallas_call.py`
//! (grid/spec normalization before the backend lowering boundary).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::core::{BlockDim, BlockSpec};
use crate::_src::pallas::mosaic_gpu::core::DimensionSemantics;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Normalizes the optional compiler setting used by `pallas_call`.
pub fn normalize_dimension_semantics(
    grid: &[usize],
    dimension_semantics: Option<&[DimensionSemantics]>,
) -> Result<Vec<DimensionSemantics>, CoreIrError> {
    match dimension_semantics {
        Some(semantics) if semantics.len() != grid.len() => Err(value_error(
            "dimension_semantics must be the same length as grid.",
        )),
        Some(semantics) => Ok(semantics.to_vec()),
        None => Ok(vec![DimensionSemantics::Parallel; grid.len()]),
    }
}

/// Splits a grid into the sequential and parallel dimensions used by the
/// wrapper. The lowering itself remains a provider boundary.
pub fn partition_grid(
    grid: &[usize],
    dimension_semantics: Option<&[DimensionSemantics]>,
) -> Result<(Vec<usize>, Vec<usize>), CoreIrError> {
    let semantics = normalize_dimension_semantics(grid, dimension_semantics)?;
    let mut sequential = Vec::new();
    let mut parallel = Vec::new();
    for (&dim, semantics) in grid.iter().zip(semantics) {
        if semantics == DimensionSemantics::Parallel {
            parallel.push(dim);
        } else {
            sequential.push(dim);
        }
    }
    Ok((sequential, parallel))
}

/// Normalizes `in_specs`/`out_specs` against their array shapes.
///
/// `None` represents the source `no_block_spec` sentinel. A block shape is
/// inferred when an index map is supplied without an explicit shape.
pub fn normalize_specs(
    specs: Option<&[Option<BlockSpec>]>,
    shapes: &[Vec<usize>],
) -> Result<Vec<BlockSpec>, CoreIrError> {
    let Some(specs) = specs.filter(|specs| !specs.is_empty()) else {
        return Ok(vec![BlockSpec::default(); shapes.len()]);
    };
    if specs.len() != shapes.len() {
        return Err(value_error(format!(
            "Expected {} block specs for {} array shapes, got {}.",
            shapes.len(),
            shapes.len(),
            specs.len()
        )));
    }
    specs
        .iter()
        .zip(shapes)
        .map(|(spec, shape)| {
            let mut spec = spec.clone().unwrap_or_default();
            if spec.block_shape.is_none() && spec.index_map.is_some() {
                spec.block_shape = Some(shape.iter().copied().map(BlockDim::Blocked).collect());
            }
            Ok(spec)
        })
        .collect()
}

/// Partitions `grid` into `(sequential_grid, parallel_grid)` according to
/// `dimension_semantics` (defaults to all `"parallel"` when `None`).
pub fn partition_grid_by_semantics(
    grid: &[usize],
    dimension_semantics: Option<&[&str]>,
) -> (Vec<usize>, Vec<usize>) {
    let mut sequential = Vec::new();
    let mut parallel = Vec::new();
    for (i, &dim) in grid.iter().enumerate() {
        let sem = dimension_semantics
            .and_then(|s| s.get(i).copied())
            .unwrap_or("parallel");
        if sem == "parallel" {
            parallel.push(dim);
        } else {
            sequential.push(dim);
        }
    }
    (sequential, parallel)
}
