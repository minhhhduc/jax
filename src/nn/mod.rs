//! Public `jax.nn` facade re-exporting `jax._src.nn`.

pub mod initializers;
pub use crate::_src::nn::*;
pub use initializers::*;
