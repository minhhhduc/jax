//! Source translation of `jax/_src/pallas/fuser/block_spec.py`
//! (`BlockIndexTransform`, the block-shape comparisons, and
//! `_init_block_transforms`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::core::{
    BlockDim, BlockSpec, Buffered, MemorySpace, ref_block_shape as core_ref_block_shape,
};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// How a block value is consumed by a fuser equation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub enum Usage {
    /// The value participates in the regular block computation.
    Regular,
    /// The value is only needed to compute a block index.
    ScalarPrefetch,
}

/// Rust form of `make_scalar_prefetch_handler`.
///
/// Python returns a callable that walks a nested tuple. Rust callers pass the
/// already-flattened path and receive the selected value with bounds checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarPrefetchHandler {
    path: Vec<usize>,
}

impl ScalarPrefetchHandler {
    pub fn new(path: impl Into<Vec<usize>>) -> Self {
        Self { path: path.into() }
    }

    pub fn select<T: Clone>(&self, values: &[T]) -> Result<T, CoreIrError> {
        if self.path.len() > 1 {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "nested scalar-prefetch RustTree selection",
            });
        }
        let index = self.path.first().copied().unwrap_or(0);
        values
            .get(index)
            .cloned()
            .ok_or_else(|| value_error(format!("scalar prefetch index {index} is out of bounds")))
    }
}

/// Build the Rust equivalent of the source scalar-prefetch selector.
pub fn make_scalar_prefetch_handler(path: &[usize]) -> ScalarPrefetchHandler {
    ScalarPrefetchHandler::new(path.to_vec())
}

/// Validate the argument shape shared by block-spec propagation entry points.
pub fn validate_block_spec_arity(expected: usize, actual: usize) -> Result<(), CoreIrError> {
    if expected != actual {
        return Err(value_error(format!(
            "Expected {expected} block specs, got {actual}"
        )));
    }
    Ok(())
}

/// Preserve the source error when a scalar-prefetching fusion has no grid.
pub fn validate_scalar_prefetch_grid(
    grid_len: Option<usize>,
    uses_scalar_prefetch: bool,
    caller_name: &str,
) -> Result<(), CoreIrError> {
    if uses_scalar_prefetch && grid_len.is_none() {
        return Err(value_error(format!(
            "Grid must be provided to {caller_name}."
        )));
    }
    Ok(())
}

/// Validate the number of scalar-prefetch values selected for one fusion.
pub fn validate_scalar_prefetch_count(
    expected: usize,
    actual: usize,
    fusion_name: &str,
) -> Result<(), CoreIrError> {
    if expected != actual {
        return Err(value_error(format!(
            "Fusion {fusion_name} prefetches {expected} scalars but was given {actual}"
        )));
    }
    Ok(())
}

/// Boundary for the tracing-heavy `pull_block_spec` implementation.
pub fn pull_block_spec_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.pull_block_spec (jaxpr tracing)",
    }
}

/// Boundary for the tracing-heavy `push_block_spec` implementation.
pub fn push_block_spec_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.push_block_spec (jaxpr tracing)",
    }
}

/// Boundary for the combined push/pull block-spec implementation.
pub fn push_pull_block_spec_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.push_pull_block_spec (jaxpr tracing)",
    }
}

/// Boundary for tracing closed-over fusion values.
pub fn get_fusion_values_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.get_fusion_values (jaxpr tracing)",
    }
}

/// Boundary for state discharge while extracting input fusion values.
pub fn get_stateful_input_fusion_values_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.get_stateful_input_fusion_values (jaxpr tracing)",
    }
}

/// Boundary for state discharge and output alias extraction.
pub fn get_stateful_output_fusion_values_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.get_stateful_output_fusion_values (jaxpr tracing)",
    }
}

/// Primitives considered stateful during block-spec propagation.
pub const STATEFUL_PRIMITIVES: [&str; 1] = ["dynamic_update_slice"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleKind {
    Usage,
    Eval,
    PullBlockSpec,
    PushBlockSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleRegistration {
    pub primitive: String,
    pub kind: RuleKind,
}

fn register_rule(primitive: impl Into<String>, kind: RuleKind) -> RuleRegistration {
    RuleRegistration {
        primitive: primitive.into(),
        kind,
    }
}

pub fn register_usage_rule(primitive: impl Into<String>) -> RuleRegistration {
    register_rule(primitive, RuleKind::Usage)
}

pub fn register_eval_rule(primitive: impl Into<String>) -> RuleRegistration {
    register_rule(primitive, RuleKind::Eval)
}

pub fn register_pull_block_spec_rule(primitive: impl Into<String>) -> RuleRegistration {
    register_rule(primitive, RuleKind::PullBlockSpec)
}

pub fn register_push_block_spec_rule(primitive: impl Into<String>) -> RuleRegistration {
    register_rule(primitive, RuleKind::PushBlockSpec)
}

pub fn compute_usage(
    jaxpr: &crate::_src::core::Jaxpr,
    _used_out: &[std::collections::BTreeSet<Usage>],
) -> Result<Vec<std::collections::BTreeSet<Usage>>, CoreIrError> {
    let _ = jaxpr;
    Err(CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.compute_usage (jaxpr usage analysis)",
    })
}

/// Source `_null_block_index_trafo` / `_select_block_indices(i)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockIndexSelector {
    /// `_null_block_index_trafo`: no index transform.
    Null,
    /// `_select_block_indices(i)`: forward the `i`th equivalent block index.
    Arg(usize),
}

/// Source `BlockIndexTransform`: a block shape and index transform used while
/// propagating block specs.
///
/// The port stores the canonical block dims that [`BlockSpec`] already holds
/// (source canonicalizes the raw `BlockDim | int | None` sequence before use).
#[derive(Clone, Debug, PartialEq)]
pub struct BlockIndexTransform {
    /// The propagated block shape.
    pub block_shape: Option<Vec<BlockDim>>,
    /// The index transform.
    pub block_index_transform: BlockIndexSelector,
    /// Terminal memory space (for `MemorySpace.KEY`), if any.
    pub memory_space: Option<MemorySpace>,
    /// Pipeline buffering mode propagated to the output block spec.
    pub pipeline_mode: Option<Buffered>,
}

/// Source `_is_squeezed` for a canonical dimension.
pub fn is_squeezed(dim: BlockDim) -> bool {
    matches!(dim, BlockDim::Squeezed)
}

/// Source `_ref_block_shape`.
pub fn ref_block_shape(block_shape: &[BlockDim]) -> Vec<usize> {
    core_ref_block_shape(block_shape)
}

/// Source `_ref_block_axis`.
pub fn ref_block_axis(block_shape: &[BlockDim], axis: usize) -> usize {
    axis - block_shape[..axis]
        .iter()
        .filter(|dim| is_squeezed(**dim))
        .count()
}

/// Source `_block_shapes_equal` (canonical comparison).
pub fn block_shapes_equal(left: Option<&[BlockDim]>, right: Option<&[BlockDim]>) -> bool {
    left == right
}

/// Source `_block_specs_equal`; `None` stands for `pallas_core.no_block_spec`.
pub fn block_specs_equal(
    left: Option<&BlockSpec>,
    right: Option<&BlockSpec>,
    strict_mode: bool,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            block_shapes_equal(left.block_shape.as_deref(), right.block_shape.as_deref())
                && (!strict_mode || left.index_map == right.index_map)
                && left.memory_space == right.memory_space
                && left.pipeline_mode == right.pipeline_mode
        }
        _ => false,
    }
}

/// Source `_init_block_transforms`: one transform per non-`no_block_spec`
/// spec, selecting the first equivalent argument.
pub fn init_block_transforms(
    block_specs: &[Option<BlockSpec>],
) -> Vec<Option<BlockIndexTransform>> {
    let mut equivalent: Vec<usize> = Vec::with_capacity(block_specs.len());
    for (index, spec) in block_specs.iter().enumerate() {
        let found = equivalent.iter().copied().find(|&candidate| {
            block_specs_equal(spec.as_ref(), block_specs[candidate].as_ref(), true)
        });
        equivalent.push(found.unwrap_or(index));
    }
    block_specs
        .iter()
        .enumerate()
        .map(|(index, spec)| {
            let spec = spec.as_ref()?;
            Some(BlockIndexTransform {
                block_shape: spec.block_shape.clone(),
                block_index_transform: BlockIndexSelector::Arg(equivalent[index]),
                memory_space: spec.memory_space,
                pipeline_mode: spec.pipeline_mode,
            })
        })
        .collect()
}

pub fn pull_block_spec() -> CoreIrError {
    pull_block_spec_boundary()
}

pub fn push_block_spec() -> CoreIrError {
    push_block_spec_boundary()
}

pub fn push_pull_block_spec() -> CoreIrError {
    push_pull_block_spec_boundary()
}

pub fn get_fusion_values() -> CoreIrError {
    get_fusion_values_boundary()
}

pub fn get_stateful_input_fusion_values() -> CoreIrError {
    get_stateful_input_fusion_values_boundary()
}

pub fn get_stateful_output_fusion_values() -> CoreIrError {
    get_stateful_output_fusion_values_boundary()
}
