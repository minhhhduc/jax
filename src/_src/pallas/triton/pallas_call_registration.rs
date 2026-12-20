//! Source translation of `jax/_src/pallas/triton/pallas_call_registration.py`
//! (`CUSTOM_CALL_TARGET_NAME`, `normalize_grid`, `avals_to_layouts`, lowering checks).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const CUSTOM_CALL_TARGET_NAME: &str = "__gpu$xla.gpu.triton";

/// Normalizes a 1..=3D grid into a 3-tuple padded with 1s.
pub fn normalize_grid(grid: &[usize]) -> Result<(usize, usize, usize), CoreIrError> {
    if grid.len() > 3 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "`grid` should have three or fewer dimensions.",
        )));
    }
    let g0 = grid.first().copied().unwrap_or(1);
    let g1 = grid.get(1).copied().unwrap_or(1);
    let g2 = grid.get(2).copied().unwrap_or(1);
    Ok((g0, g1, g2))
}

/// Returns descending minor-to-major layout permutations for each rank.
pub fn avals_to_layouts(ndims: &[usize]) -> Vec<Vec<usize>> {
    ndims.iter().map(|&n| (0..n).rev().collect()).collect()
}

/// Validates Triton backend lowering constraints.
pub fn validate_triton_lowering_args(
    num_dynamic_grid_bounds: usize,
    num_index_operands: usize,
    has_mesh: bool,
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
    if has_mesh {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "mesh is not supported in the Triton backend",
        )));
    }
    Ok(())
}

/// The resolved Triton compiler parameters for one lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedCompilerParams {
    /// `num_warps`.
    pub num_warps: usize,
    /// `num_stages`.
    pub num_stages: usize,
}

/// Source compiler-parameter defaults: 4 warps, and 1 stage on ROCm or 3
/// otherwise.
pub fn resolve_compiler_params(
    params: Option<&crate::_src::pallas::triton::core::CompilerParams>,
    lowering_platform: &str,
) -> ResolvedCompilerParams {
    let num_warps = params
        .and_then(|params| params.num_warps)
        .unwrap_or(4);
    let num_stages = params
        .and_then(|params| params.num_stages)
        .unwrap_or(if lowering_platform == "rocm" { 1 } else { 3 });
    ResolvedCompilerParams {
        num_warps,
        num_stages,
    }
}
