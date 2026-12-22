//! Port of `jax/_src/pallas/mosaic/lowering.py` (core constants and stubs).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::pallas::mosaic::core::{CoreType, GridDimensionSemantics};

/// Booleans are stored as `int32` in Mosaic memrefs (`BOOL_MEMREF_TYPE`).
pub const BOOL_MEMREF_DTYPE: DType = DType::Int32;

/// Value interpreted as a dynamic dimension by MLIR (`MLIR_DYNAMIC`).
pub const MLIR_DYNAMIC: i64 = i64::MIN;

/// Upper bound for specialized Mosaic dimensions (`DIM_UPPER_BOUND`).
pub const DIM_UPPER_BOUND: i32 = i32::MAX;

/// Lower bound for specialized Mosaic dimensions (`DIM_LOWER_BOUND`).
pub const DIM_LOWER_BOUND: i32 = -128;

pub const MODULE_NAME: &str = "lowering";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn assertion_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, message))
}

/// Contract-only dynamic-shape placeholder table used before MLIR lowering.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoweringDynamicShapeEnv {
    entries: Vec<(String, i32)>,
}

impl LoweringDynamicShapeEnv {
    /// Source `snapshot`, retaining insertion order for attribute emission.
    pub fn snapshot(&self) -> Vec<(String, i32)> {
        self.entries.clone()
    }

    /// Source `to_placeholder`; Mosaic reserves 128 values below INT32_MAX.
    pub fn to_placeholder(&mut self, dim_expr: impl Into<String>) -> Result<i32, CoreIrError> {
        let dim_expr = dim_expr.into();
        if let Some((_, placeholder)) = self.entries.iter().find(|(expr, _)| expr == &dim_expr) {
            return Ok(*placeholder);
        }
        if self.entries.len() >= 128 {
            return Err(value_error(
                "Too many dynamic shapes in the input. Mosaic currently only supports up to 128 dynamic dimension values.",
            ));
        }
        let placeholder = DIM_UPPER_BOUND - self.entries.len() as i32;
        self.entries.push((dim_expr, placeholder));
        Ok(placeholder)
    }
}

/// Frontend state needed by program-id and num-programs contracts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringContextContract {
    pub grid_sizes: Vec<usize>,
    pub vmapped_dims: Vec<usize>,
    pub kernel_type: CoreType,
    pub forward_compatible: bool,
}

impl LoweringContextContract {
    pub fn new(
        grid_sizes: Vec<usize>,
        vmapped_dims: Vec<usize>,
        kernel_type: CoreType,
        forward_compatible: bool,
    ) -> Result<Self, CoreIrError> {
        if let Some(axis) = vmapped_dims.iter().find(|&&axis| axis >= grid_sizes.len()) {
            return Err(value_error(format!("Invalid vmapped grid axis {axis}")));
        }
        Ok(Self {
            grid_sizes,
            vmapped_dims,
            kernel_type,
            forward_compatible,
        })
    }

    pub const fn grid_rank(&self) -> usize {
        self.grid_sizes.len()
    }

    pub fn validate_program_id(&self, axis: usize) -> Result<(), CoreIrError> {
        if self.grid_sizes.is_empty() {
            return Err(value_error(
                "program id was requested but no grid was provided.",
            ));
        }
        if axis >= self.grid_sizes.len() {
            return Err(value_error(format!("Invalid axis {axis} for program id")));
        }
        Ok(())
    }

    pub fn validate_num_programs(&self, axis: usize) -> Result<(), CoreIrError> {
        let user_axes = self
            .grid_sizes
            .iter()
            .enumerate()
            .filter(|(index, _)| !self.vmapped_dims.contains(index))
            .count();
        if axis >= user_axes {
            return Err(value_error(format!("Invalid axis {axis} for num_programs")));
        }
        Ok(())
    }
}

/// Canonicalizes an already validated dimension semantic.
pub const fn canonicalize_dimension_semantic(
    semantic: GridDimensionSemantics,
) -> GridDimensionSemantics {
    semantic
}

/// Validates the user grid/semantic contract before native lowering.
pub fn validate_grid_mapping_contract(
    grid_rank: usize,
    vmapped_dims: &[usize],
    dimension_semantics: &[GridDimensionSemantics],
) -> Result<(), CoreIrError> {
    let user_grid_rank = grid_rank.saturating_sub(vmapped_dims.len());
    if user_grid_rank != dimension_semantics.len() {
        return Err(value_error(format!(
            "Length of grid does not match length of dimension semantics. len(grid)={user_grid_rank}, dimension_semantics.len()={}",
            dimension_semantics.len()
        )));
    }
    if vmapped_dims.len() + dimension_semantics.len() != grid_rank {
        return Err(assertion_error(format!(
            "Misconfigured grid: vmapped_dims={vmapped_dims:?}, dimension_semantics={dimension_semantics:?}, grid_rank={grid_rank}"
        )));
    }
    Ok(())
}

/// Native MLIR lowering remains a provider boundary.
pub fn lowering_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.mosaic.lowering (native MLIR lowering)",
    }
}
