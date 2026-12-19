//! Source translation of `jax/experimental/mosaic/gpu/core.py`
//! (IR version and shared memory limit guard).

pub const KERNEL_NAME: &str = "core";
/// Tracks the latest Mosaic GPU IR version with a monthly delay.
pub const FWD_COMPAT_IR_VERSION: usize = 9;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedMemoryConfig {
    pub artificial_limit: Option<usize>,
}

impl SharedMemoryConfig {
    pub fn with_limit(limit: usize) -> Self {
        Self {
            artificial_limit: Some(limit),
        }
    }
}
