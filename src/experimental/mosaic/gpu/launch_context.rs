//! Port of `jax/experimental/mosaic/gpu/launch_context.py`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchContext {
    pub grid: [usize; 3],
}
