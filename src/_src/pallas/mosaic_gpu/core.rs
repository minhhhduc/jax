//! Source translation of `jax/_src/pallas/mosaic_gpu/core.py`
//! (alignment constants and `TraceScope`).

pub const SMEM_ALIGNMENT: usize = 1024;
pub const TMEM_COL_ALIGNMENT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceScope {
    Warp,
    Warpgroup,
}

impl TraceScope {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warp => "warp",
            Self::Warpgroup => "warpgroup",
        }
    }
}
