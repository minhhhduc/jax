//! Source translation of `jax/_src/pallas/triton/pallas_call_registration.py`
//! (`CUSTOM_CALL_TARGET_NAME`, `normalize_grid`, `avals_to_layouts`, lowering checks).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const CUSTOM_CALL_TARGET_NAME: &str = "__gpu$xla.gpu.triton";

/// Contract sent to the native custom-call boundary by `pallas_call_lowering`.
/// The Triton module bytecode is intentionally not represented here: native
/// lowering owns that payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PallasCallDescriptor {
    pub custom_call_target: &'static str,
    pub name: String,
    pub grid: (usize, usize, usize),
    pub num_warps: usize,
    pub num_stages: usize,
    pub debug: bool,
    pub operand_layouts: Vec<Vec<usize>>,
    pub result_layouts: Vec<Vec<usize>>,
    pub input_output_aliases: Vec<(usize, usize)>,
    pub serialized_metadata: Option<String>,
}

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

/// Scalar form accepted by the Python `StaticGrid` helper.
pub fn normalize_grid_scalar(grid: usize) -> (usize, usize, usize) {
    (grid, 1, 1)
}

/// Returns descending minor-to-major layout permutations for each rank.
pub fn avals_to_layouts(ndims: &[usize]) -> Vec<Vec<usize>> {
    ndims.iter().map(|&n| (0..n).rev().collect()).collect()
}

/// Matches `mlir.sanitize_name` for the module name used in backend config.
pub fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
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

/// Keeps the source runtime failure class/message when GPU discovery fails.
pub fn validate_gpu_available(available: bool) -> Result<(), CoreIrError> {
    if available {
        return Ok(());
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::RuntimeError,
        "No supported GPU devices found, please specify an abstract GPU device using AbstractDevice. See jax.sharding.use_abstract_mesh method for example.",
    )))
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
    let num_warps = params.and_then(|params| params.num_warps).unwrap_or(4);
    let num_stages = params
        .and_then(|params| params.num_stages)
        .unwrap_or(if lowering_platform == "rocm" { 1 } else { 3 });
    ResolvedCompilerParams {
        num_warps,
        num_stages,
    }
}

/// Builds the complete frontend contract for the Triton custom call.
pub fn build_pallas_call_descriptor(
    name: &str,
    grid: &[usize],
    lowering_platform: &str,
    params: Option<&crate::_src::pallas::triton::core::CompilerParams>,
    operand_ndims: &[usize],
    result_ndims: &[usize],
    input_output_aliases: &[(usize, usize)],
    debug: bool,
    metadata: Option<&BTreeMap<String, String>>,
    num_dynamic_grid_bounds: usize,
    num_index_operands: usize,
    has_mesh: bool,
) -> Result<PallasCallDescriptor, CoreIrError> {
    validate_triton_lowering_args(num_dynamic_grid_bounds, num_index_operands, has_mesh)?;
    let params = resolve_compiler_params(params, lowering_platform);
    let serialized_metadata = metadata
        .map(serde_json::to_string)
        .transpose()
        .map_err(|error| {
            CoreIrError::Source(SourceError::with_cause(
                SourceErrorClass::RuntimeError,
                "failed to serialize Triton metadata",
                error,
            ))
        })?;
    Ok(PallasCallDescriptor {
        custom_call_target: CUSTOM_CALL_TARGET_NAME,
        name: sanitize_name(name),
        grid: normalize_grid(grid)?,
        num_warps: params.num_warps,
        num_stages: params.num_stages,
        debug,
        operand_layouts: avals_to_layouts(operand_ndims),
        result_layouts: avals_to_layouts(result_ndims),
        input_output_aliases: input_output_aliases.to_vec(),
        serialized_metadata,
    })
}
