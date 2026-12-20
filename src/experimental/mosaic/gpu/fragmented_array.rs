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

/// Source `Rounding`: PTX rounding modes used by conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// Round to nearest, ties to even.
    ToNearestEven,
    /// Round toward positive infinity.
    ToPositiveInfinity,
    /// Round toward zero.
    ToZero,
}

impl Rounding {
    /// Source `ptx` mnemonic.
    pub const fn ptx(self) -> &'static str {
        match self {
            Self::ToNearestEven => "rn",
            Self::ToPositiveInfinity => "rp",
            Self::ToZero => "rz",
        }
    }
}

/// Source `enumerate_negative`: indices are negative offsets into `elems`.
pub fn enumerate_negative<T: Clone>(elems: &[T]) -> Vec<(isize, T)> {
    let offset = elems.len() as isize;
    elems
        .iter()
        .enumerate()
        .map(|(index, elem)| (index as isize - offset, elem.clone()))
        .collect()
}

/// Source `Unreduced`: a dimension not yet reduced across warps or lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unreduced {
    /// The unreduced factor.
    pub times: usize,
}

/// Source `can_relayout_wgmma_4x_to_wgmma_2x`.
pub const fn can_relayout_wgmma_4x_to_wgmma_2x(bitwidth: usize) -> bool {
    bitwidth == 4
}

/// Source `can_relayout_wgmma_2x_to_wgmma`.
pub const fn can_relayout_wgmma_2x_to_wgmma(bitwidth: usize) -> bool {
    matches!(bitwidth, 4 | 8 | 16)
}

/// Source `tmem_native_layout`.
pub fn tmem_native_layout(
    vector_length: usize,
) -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    use crate::experimental::mosaic::gpu::layouts::{FragmentedLayout, WarpOrLaneDim};
    FragmentedLayout::TiledLayout {
        tiles: vec![
            vec![128, vector_length as i64],
            vec![32, vector_length as i64],
        ],
        warp_dims: vec![WarpOrLaneDim::Dim(-4)],
        lane_dims: vec![WarpOrLaneDim::Dim(-2)],
        vector_dim: -1,
    }
}

/// Source `TMEM_NATIVE_LAYOUT`.
pub fn tmem_native_layout_default() -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    tmem_native_layout(2)
}

/// Source `TMA_INDICES_LAYOUT`.
pub fn tma_indices_layout() -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    use crate::experimental::mosaic::gpu::layouts::{
        FragmentedLayout, Replicated, WarpOrLaneDim,
    };
    FragmentedLayout::TiledLayout {
        tiles: vec![vec![16], vec![4]],
        warp_dims: vec![WarpOrLaneDim::Dim(-2)],
        lane_dims: vec![WarpOrLaneDim::Replicated(Replicated { times: 32 })],
        vector_dim: -1,
    }
}

/// Source `TMA_INDICES_4_LAYOUT`.
pub fn tma_indices_4_layout() -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    use crate::experimental::mosaic::gpu::layouts::{
        FragmentedLayout, Replicated, WarpOrLaneDim,
    };
    FragmentedLayout::TiledLayout {
        tiles: vec![vec![4]],
        warp_dims: vec![WarpOrLaneDim::Replicated(Replicated { times: 4 })],
        lane_dims: vec![WarpOrLaneDim::Replicated(Replicated { times: 32 })],
        vector_dim: -1,
    }
}
