//! Source translation of `jax/experimental/mosaic/gpu/fragmented_array.py`
//! (`Tiling` expression, validation, and `tile_shape`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const SMEM_BANKS: usize = 32;
pub const SMEM_BANK_BYTES: usize = 4;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentedArrayLayout {
    pub num_warps: usize,
}

/// Exact translation of `Tiling`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tiling {
    pub tiles: Vec<Vec<usize>>,
}

impl Tiling {
    pub fn new(tiles: Vec<Vec<usize>>) -> Result<Self, CoreIrError> {
        if let Some(first) = tiles.first() {
            let mut last_rank = first.len();
            for tile in &tiles {
                if tile.len() > last_rank {
                    return Err(value_error("Tiles must have a decreasing rank"));
                }
                if tile.is_empty() {
                    return Err(value_error("Tiles must not be empty"));
                }
                if tile.contains(&0) {
                    return Err(value_error(format!(
                        "Tile shape must only have positive sizes, got: {tiles:?}"
                    )));
                }
                last_rank = tile.len();
            }
        }
        Ok(Self { tiles })
    }

    /// Computes the shape of an array after applying all tiling levels.
    pub fn tile_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let mut cur = shape.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(value_error(format!(
                    "Tiling {:?} does not apply to shape {:?}",
                    self.tiles, shape
                )));
            }
            let split = cur.len() - tile.len();
            let untiled = &cur[..split];
            let tiled = &cur[split..];
            for (&s, &t) in tiled.iter().zip(tile.iter()) {
                if !s.is_multiple_of(t) {
                    return Err(value_error(format!(
                        "Tiling {:?} does not apply to shape {:?}",
                        self.tiles, shape
                    )));
                }
            }
            let mut next = Vec::with_capacity(untiled.len() + tile.len() * 2);
            next.extend_from_slice(untiled);
            for (&s, &t) in tiled.iter().zip(tile.iter()) {
                next.push(s / t);
            }
            next.extend_from_slice(tile);
            cur = next;
        }
        Ok(cur)
    }
}
