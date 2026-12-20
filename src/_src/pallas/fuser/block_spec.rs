//! Source translation of `jax/_src/pallas/fuser/block_spec.py`
//! (`BlockIndexTransform`, the block-shape comparisons, and
//! `_init_block_transforms`).

use crate::_src::pallas::core::{
    BlockDim, BlockSpec, Buffered, MemorySpace, ref_block_shape as core_ref_block_shape,
};

/// Primitives considered stateful during block-spec propagation.
pub const STATEFUL_PRIMITIVES: [&str; 1] = ["dynamic_update_slice"];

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
pub fn block_shapes_equal(
    left: Option<&[BlockDim]>,
    right: Option<&[BlockDim]>,
) -> bool {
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
