//! Source translation of `jax/_src/pallas/mosaic_gpu/layout_rules.py`
//! (`GPUTiledLayout` and its array validation).
//!
//! The MLIR-facing helpers (`aval_to_ir_type`, `assume_layout`,
//! `mgpu_layout_rule`) need the Mosaic GPU dialect and are reported as
//! provider boundaries.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::experimental::mosaic::gpu::fragmented_array::Tiling;
use crate::experimental::mosaic::gpu::layouts::{FragmentedLayout, WarpOrLaneDim};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Source `GPUTiledLayout`: a fragmented tiled layout with major-to-minor warp
/// and lane dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GPUTiledLayout {
    /// The tiling.
    pub tiling: Tiling,
    /// Warp dimensions, major-to-minor.
    pub warp_dims: Vec<WarpOrLaneDim>,
    /// Lane dimensions, major-to-minor.
    pub lane_dims: Vec<WarpOrLaneDim>,
    /// The vectorized dimension.
    pub vector_dim: i64,
}

fn to_usize_tiles(tiles: &[Vec<i64>]) -> Result<Vec<Vec<usize>>, CoreIrError> {
    tiles
        .iter()
        .map(|tile| {
            tile.iter()
                .map(|&size| {
                    let size = usize::try_from(size).map_err(|_| {
                        value_error(format!(
                            "Tile shape must only have positive sizes, got: {tiles:?}"
                        ))
                    })?;
                    if size == 0 {
                        return Err(value_error(format!(
                            "Tile shape must only have positive sizes, got: {tiles:?}"
                        )));
                    }
                    Ok(size)
                })
                .collect()
        })
        .collect()
}

impl GPUTiledLayout {
    /// The base tile shape (the first tiling level, or empty if none).
    pub fn base_tile_shape(&self) -> &[usize] {
        self.tiling.tiles.first().map(Vec::as_slice).unwrap_or(&[])
    }

    /// Source `_from_fa_layout`: only unreduced-free tiled layouts convert.
    pub fn from_fa_layout(layout: &FragmentedLayout) -> Result<Self, CoreIrError> {
        let FragmentedLayout::TiledLayout {
            tiles,
            warp_dims,
            lane_dims,
            vector_dim,
        } = layout
        else {
            return Err(not_implemented(format!(
                "Unsupported layout type: {layout:?}"
            )));
        };
        Ok(Self {
            tiling: Tiling::new(to_usize_tiles(tiles)?)?,
            warp_dims: warp_dims.clone(),
            lane_dims: lane_dims.clone(),
            vector_dim: *vector_dim,
        })
    }

    /// Source `GPUTiledLayout.for_array`: validates `shape` against the base
    /// tile and converts the core layout.
    pub fn for_array(shape: &[usize], layout: &FragmentedLayout) -> Result<Self, CoreIrError> {
        let FragmentedLayout::TiledLayout { tiles, .. } = layout else {
            return Err(not_implemented(format!(
                "Unsupported layout type: {layout:?}"
            )));
        };
        let canonical_tiles = to_usize_tiles(tiles)?;
        let tile = canonical_tiles.first().map(Vec::as_slice).unwrap_or(&[]);
        let tile_ndim = tile.len();
        if tile_ndim == 0 {
            return Err(value_error("0-dimensional tiles are not supported."));
        }
        if shape.len() < tile_ndim {
            return Err(value_error(format!(
                "Array of dimension {} can not be tiled with a {tile_ndim}-dimensional tile",
                shape.len()
            )));
        }
        for (&size, &tile_size) in shape[shape.len() - tile_ndim..].iter().zip(tile) {
            if !size.is_multiple_of(tile_size) {
                return Err(value_error(format!(
                    "Array shape {shape:?} is not divisible by tile shape {tile:?}"
                )));
            }
        }
        Self::from_fa_layout(layout)
    }
}

/// Source `aval_to_ir_type`: needs the MLIR vector type and dtype mapping.
pub fn aval_to_ir_type() -> CoreIrError {
    crate::_src::core::CoreIrError::UnsupportedProvider {
        operation: "layout_rules.aval_to_ir_type (MLIR vector type)",
    }
}

/// Source `assume_layout`: emits a layout-cast dialect operation.
pub fn assume_layout() -> CoreIrError {
    crate::_src::core::CoreIrError::UnsupportedProvider {
        operation: "layout_rules.assume_layout (mosaic_gpu dialect)",
    }
}

/// Source `mgpu_layout_rule`: builds a Mosaic GPU module.
pub fn mgpu_layout_rule() -> CoreIrError {
    crate::_src::core::CoreIrError::UnsupportedProvider {
        operation: "layout_rules.mgpu_layout_rule (Mosaic GPU module)",
    }
}
