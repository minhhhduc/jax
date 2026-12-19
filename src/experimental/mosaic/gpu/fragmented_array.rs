//! Port of `jax/experimental/mosaic/gpu/fragmented_array.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentedArrayLayout {
    pub num_warps: usize,
}
