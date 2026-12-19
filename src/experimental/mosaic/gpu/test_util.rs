//! Source translation of `jax/experimental/mosaic/gpu/test_util.py`
//! (`RegisterLayout`).

pub const KERNEL_NAME: &str = "test_util";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegisterLayout {
    Wgmma,
    WgSplat,
    WgStrided,
    Tcgen05,
    Tcgen05M64Collective,
    Tcgen05TmemNative,
    SmemGmemCopy,
    TmaIndices,
    TmaIndices4,
}

impl RegisterLayout {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Wgmma => "WGMMA",
            Self::WgSplat => "WG_SPLAT",
            Self::WgStrided => "WG_STRIDED",
            Self::Tcgen05 => "TCGEN05",
            Self::Tcgen05M64Collective => "TCGEN05_M64_COLLECTIVE",
            Self::Tcgen05TmemNative => "TCGEN05_TMEM_NATIVE",
            Self::SmemGmemCopy => "SMEM_GMEM_COPY",
            Self::TmaIndices => "TMA_INDICES",
            Self::TmaIndices4 => "TMA_INDICES_4",
        }
    }
}
