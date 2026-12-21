//! Port of `jax/experimental/compilation_cache` facade.

pub use crate::_src::compilation_cache::{cache_dir, reset_cache, set_cache_dir};
pub use crate::_src::compilation_cache_interface::*;

pub mod compilation_cache;
