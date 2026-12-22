//! Port of `jax/_src/blocked_sampler.py`: block-invariant key folding and
//! tile sampling.
//!
//! Scope: the concrete-integer form of `_compute_tile_index`, the nested key
//! grid of `blocked_fold_in` (flattened with an explicit shape) and
//! `sample_block` assembled with `lax.concatenate`.
//!
//! The source helpers accept traced array indices; this port takes concrete
//! `usize` indices and reports that difference instead of guessing a traced
//! path.

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::random::prng::PrngKey;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Number of blocks of `block_size` covering `total_size`.
pub fn num_blocks(total_size: usize, block_size: usize) -> usize {
    if block_size == 0 {
        0
    } else {
        total_size.div_ceil(block_size)
    }
}

/// The `(start, end)` bounds of block `block_idx`.
///
/// Blocks past `total_size` yield an empty `(total_size, total_size)` range.
pub fn block_bounds(block_idx: usize, block_size: usize, total_size: usize) -> (usize, usize) {
    let start = (block_idx * block_size).min(total_size);
    (start, (start + block_size).min(total_size))
}

/// Source `_compute_tile_index`: the row-major index of a tile inside the
/// global tiling.
pub fn compute_tile_index(
    block_index: &[usize],
    block_size_in_tiles: &[usize],
    total_size_in_tiles: &[usize],
    tile_index_in_block: &[usize],
) -> usize {
    let ndims = block_index.len();
    let mut dim_size: usize = 1;
    let mut total: usize = 0;
    for i in (0..ndims).rev() {
        let dim_idx = tile_index_in_block[i] + block_index[i] * block_size_in_tiles[i];
        total += dim_idx * dim_size;
        dim_size *= total_size_in_tiles[i];
    }
    total
}

/// The flattened grid of keys returned by [`blocked_fold_in`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyGrid {
    /// The grid shape (`block_size // tile_size` per axis).
    pub shape: Vec<usize>,
    /// Keys in row-major order.
    pub keys: Vec<PrngKey>,
}

impl KeyGrid {
    /// The key at a row-major multi-index.
    pub fn get(&self, index: &[usize]) -> Option<PrngKey> {
        if index.len() != self.shape.len() {
            return None;
        }
        let mut flat = *index.first()?;
        if flat >= self.shape[0] {
            return None;
        }
        for (axis, &coordinate) in index.iter().enumerate().skip(1) {
            let dim = self.shape[axis];
            if coordinate >= dim {
                return None;
            }
            flat = flat * dim + coordinate;
        }
        self.keys.get(flat).copied()
    }
}

/// Source `blocked_fold_in`: one key per tile of the block at `block_index`.
pub fn blocked_fold_in(
    global_key: PrngKey,
    total_size: &[usize],
    block_size: &[usize],
    tile_size: &[usize],
    block_index: &[usize],
) -> Result<KeyGrid, CoreIrError> {
    if block_size.len() != tile_size.len()
        || block_size.len() != total_size.len()
        || block_size.len() != block_index.len()
    {
        return Err(value_error(
            "block_size, tile_size, total_size and block_index must have equal length",
        ));
    }
    if tile_size.contains(&0) {
        return Err(value_error("tile_size entries must be positive"));
    }
    if block_size
        .iter()
        .zip(tile_size)
        .any(|(block, tile)| block % tile != 0)
    {
        return Err(value_error("block_size entries must be divisible by tile_size entries"));
    }
    if block_index
        .iter()
        .zip(total_size.iter().zip(block_size))
        .any(|(&index, (&total, &block))| index >= num_blocks(total, block))
    {
        return Err(value_error("block_index is outside total_size"));
    }
    let block_size_in_tiles: Vec<usize> = block_size
        .iter()
        .zip(tile_size.iter())
        .map(|(&block, &tile)| block / tile)
        .collect();
    let total_size_in_tiles: Vec<usize> = total_size
        .iter()
        .zip(tile_size.iter())
        .map(|(&total, &tile)| total.div_ceil(tile))
        .collect();
    let count = block_size_in_tiles.iter().try_fold(1usize, |count, &size| {
        count.checked_mul(size)
    }).ok_or_else(|| value_error("blocked sampler tile count overflows usize"))?;
    let mut keys = Vec::with_capacity(count);
    let mut prefix = vec![0usize; block_size_in_tiles.len()];
    for flat in 0..count {
        // Decode the row-major tile prefix.
        let mut remainder = flat;
        for axis in (0..block_size_in_tiles.len()).rev() {
            let dim = block_size_in_tiles[axis];
            prefix[axis] = remainder % dim.max(1);
            remainder /= dim.max(1);
        }
        let tile_index = compute_tile_index(
            block_index,
            &block_size_in_tiles,
            &total_size_in_tiles,
            &prefix,
        );
        let tile_index = u32::try_from(tile_index)
            .map_err(|_| value_error("blocked sampler tile index overflows u32"))?;
        keys.push(global_key.fold_in(tile_index));
    }
    Ok(KeyGrid {
        shape: block_size_in_tiles,
        keys,
    })
}

/// Source `sample_block`: draw every tile and concatenate them per axis.
///
/// `sampler` receives a tile key and the tile shape.
pub fn sample_block<F>(
    sampler: F,
    keys: &KeyGrid,
    block_size: &[usize],
    tile_size: &[usize],
) -> Result<CoreIrValue, CoreIrError>
where
    F: Fn(PrngKey, &[usize]) -> Result<CoreIrValue, CoreIrError>,
{
    if block_size.len() != tile_size.len() || block_size.len() != keys.shape.len() {
        return Err(value_error(
            "block_size, tile_size and the key grid must have equal rank",
        ));
    }
    if tile_size.contains(&0) || block_size.iter().zip(tile_size).any(|(block, tile)| block % tile != 0) {
        return Err(value_error("block_size entries must be divisible by tile_size entries"));
    }
    let size_in_tiles: Vec<usize> = block_size
        .iter()
        .zip(tile_size.iter())
        .map(|(&block, &tile)| block / tile)
        .collect();
    if size_in_tiles != keys.shape {
        return Err(value_error(
            "the key grid shape must equal block_size // tile_size",
        ));
    }
    fn build<F>(
        sampler: &F,
        keys: &KeyGrid,
        size_in_tiles: &[usize],
        tile_size: &[usize],
        axis: usize,
        prefix: &mut Vec<usize>,
    ) -> Result<CoreIrValue, CoreIrError>
    where
        F: Fn(PrngKey, &[usize]) -> Result<CoreIrValue, CoreIrError>,
    {
        if axis == size_in_tiles.len() {
            let key = keys.get(prefix).ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::IndexError,
                    "tile key is missing from the key grid",
                ))
            })?;
            return sampler(key, tile_size);
        }
        let mut pieces = Vec::with_capacity(size_in_tiles[axis]);
        for index in 0..size_in_tiles[axis] {
            prefix.push(index);
            pieces.push(build(sampler, keys, size_in_tiles, tile_size, axis + 1, prefix)?);
            prefix.pop();
        }
        if pieces.len() == 1 {
            return Ok(pieces.pop().expect("one piece"));
        }
        crate::_src::lax::lax::concatenate(&pieces, axis)
    }
    build(&sampler, keys, &size_in_tiles, tile_size, 0, &mut Vec::new())
}
