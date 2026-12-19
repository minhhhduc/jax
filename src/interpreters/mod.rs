//! Public `jax.interpreters` namespace re-exporting `jax._src.interpreters`.

pub use crate::_src::interpreters::{ad, batching, mlir, partial_eval, pxla, remat};
pub mod xla;
