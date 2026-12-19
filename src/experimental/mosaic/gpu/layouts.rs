//! Source translation of `jax/experimental/mosaic/gpu/layouts.py`.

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
