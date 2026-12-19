//! Port of `jax/experimental/mosaic/gpu/layouts.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutKind {
    Wgmma,
    Tcgen05,
    Splat,
    Replicated,
}
