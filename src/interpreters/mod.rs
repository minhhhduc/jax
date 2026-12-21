//! Public `jax.interpreters` namespace.

pub mod ad;
pub mod batching;
pub mod mlir;
pub mod partial_eval;
pub mod pxla;
pub use crate::_src::interpreters::{register_exclusion, remat};
pub mod xla;

/// The source `jax.interpreters` package has no eager exports; importing it
/// only installs its traceback-exclusion hook.
pub const INTERPRETERS_PUBLIC_EXPORTS: &[&str] = &[];
