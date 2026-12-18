//! Upstream `jax/numpy` translation.
//!
//! `jax.numpy` re-exports the public array API implemented in
//! [`lax_numpy`], mirroring `jax/numpy/__init__.py`.

pub mod fft;
pub mod lax_numpy;
pub mod linalg;

pub use lax_numpy::*;
