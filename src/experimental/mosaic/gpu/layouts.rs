//! Source translation of `jax/experimental/mosaic/gpu/layouts.py`.

use crate::_src::core::CoreIrError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutKind {
    Wgmma,
    WgmmaRow,
    WgmmaTransposed,
    Tcgen05,
    Tcgen05Transposed,
    TmemNative,
    Splat,
    Strided,
    Tiled,
    Replicated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Replicated {
    pub times: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WarpOrLaneDim {
    Dim(i64),
    Replicated(Replicated),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FragmentedLayout {
    WGSplatFragLayout {
        shape: Vec<i64>,
    },
    WGStridedFragLayout {
        shape: Vec<i64>,
        vec_size: usize,
    },
    TiledLayout {
        tiles: Vec<Vec<i64>>,
        warp_dims: Vec<WarpOrLaneDim>,
        lane_dims: Vec<WarpOrLaneDim>,
        vector_dim: i64,
    },
    Named(LayoutKind),
}

/// Native-independent representation of the three Mosaic GPU layout
/// attributes exchanged at the MLIR boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutAttr {
    WGSplat {
        shape: Vec<i64>,
    },
    WGStrided {
        shape: Vec<i64>,
        vector_size: usize,
    },
    Tiled {
        tiles: Vec<Vec<i64>>,
        warp_dims: Vec<WarpOrLaneDim>,
        lane_dims: Vec<WarpOrLaneDim>,
        vector_dim: i64,
    },
}

impl FragmentedLayout {
    /// The first tiling action is the divisibility-constrained base tile.
    pub fn base_tile_shape(&self) -> Option<&[i64]> {
        match self {
            Self::TiledLayout { tiles, .. } => tiles.first().map(Vec::as_slice),
            _ => None,
        }
    }
}

/// Convert a layout into the descriptor consumed by the MLIR boundary.
pub fn to_layout_attr(layout: &FragmentedLayout) -> Result<LayoutAttr, CoreIrError> {
    match layout {
        FragmentedLayout::WGSplatFragLayout { shape } => Ok(LayoutAttr::WGSplat {
            shape: shape.clone(),
        }),
        FragmentedLayout::WGStridedFragLayout { shape, vec_size } => Ok(LayoutAttr::WGStrided {
            shape: shape.clone(),
            vector_size: *vec_size,
        }),
        FragmentedLayout::TiledLayout {
            tiles,
            warp_dims,
            lane_dims,
            vector_dim,
        } => Ok(LayoutAttr::Tiled {
            tiles: tiles.clone(),
            warp_dims: warp_dims.clone(),
            lane_dims: lane_dims.clone(),
            vector_dim: *vector_dim,
        }),
        FragmentedLayout::Named(_) => Err(CoreIrError::NotImplemented {
            method: "layouts.to_layout_attr named layout",
        }),
    }
}

/// Reconstruct a layout from the native-independent descriptor.
pub fn from_layout_attr(attr: &LayoutAttr) -> FragmentedLayout {
    match attr {
        LayoutAttr::WGSplat { shape } => FragmentedLayout::WGSplatFragLayout {
            shape: shape.clone(),
        },
        LayoutAttr::WGStrided { shape, vector_size } => FragmentedLayout::WGStridedFragLayout {
            shape: shape.clone(),
            vec_size: *vector_size,
        },
        LayoutAttr::Tiled {
            tiles,
            warp_dims,
            lane_dims,
            vector_dim,
        } => FragmentedLayout::TiledLayout {
            tiles: tiles.clone(),
            warp_dims: warp_dims.clone(),
            lane_dims: lane_dims.clone(),
            vector_dim: *vector_dim,
        },
    }
}

/// Check whether a splat layout can feed a tiled layout without changing its
/// trailing tile shape.
pub fn splat_is_compatible_with_tiled(splat: &FragmentedLayout, tiled: &FragmentedLayout) -> bool {
    let (FragmentedLayout::WGSplatFragLayout { shape }, Some(base_tile)) =
        (splat, tiled.base_tile_shape())
    else {
        return false;
    };
    if shape.len() < base_tile.len() {
        return false;
    }
    shape[shape.len() - base_tile.len()..]
        .iter()
        .zip(base_tile)
        .all(|(&size, &tile)| tile > 0 && size >= 0 && size % tile == 0)
}

/// Exact translation of `pprint_layout`.
pub fn pprint_layout(layout: &FragmentedLayout) -> &'static str {
    match layout {
        FragmentedLayout::Named(LayoutKind::Wgmma) => "WGMMA",
        FragmentedLayout::Named(LayoutKind::WgmmaRow) => "WGMMA_ROW",
        FragmentedLayout::Named(LayoutKind::WgmmaTransposed) => "WGMMA_TRANSPOSED",
        FragmentedLayout::Named(LayoutKind::Tcgen05) => "TCGEN05",
        FragmentedLayout::Named(LayoutKind::Tcgen05Transposed) => "TCGEN05_TRANSPOSED",
        FragmentedLayout::Named(LayoutKind::TmemNative) => "TCGEN05_TMEM_NATIVE",
        FragmentedLayout::WGSplatFragLayout { .. } => "WGSplatFragLayout",
        FragmentedLayout::WGStridedFragLayout { .. } => "WGStridedFragLayout",
        FragmentedLayout::TiledLayout { .. } => "TiledLayout",
        _ => "Layout",
    }
}

/// Formats a layout into its `#mosaic_gpu.*` MLIR attribute representation.
pub fn to_layout_attr_string(layout: &FragmentedLayout) -> String {
    match layout {
        FragmentedLayout::WGSplatFragLayout { shape } => {
            format!("#mosaic_gpu.WGSplatFragLayout<{shape:?}>")
        }
        FragmentedLayout::WGStridedFragLayout { shape, vec_size } => {
            format!("#mosaic_gpu.WGStridedFragLayout<{shape:?}, vec={vec_size}>")
        }
        FragmentedLayout::TiledLayout {
            tiles, vector_dim, ..
        } => {
            format!("#mosaic_gpu.TiledLayout<{tiles:?}, vector_dim={vector_dim}>")
        }
        FragmentedLayout::Named(kind) => format!("#mosaic_gpu.Named<{kind:?}>"),
    }
}
