//! Upstream `jax/numpy` translation.
//!
//! `jax.numpy` re-exports the public array API implemented in
//! [`lax_numpy`], mirroring `jax/numpy/__init__.py`.

use crate::_src::core::CoreIrError;

pub mod fft;
pub mod lax_numpy;
pub mod linalg;

#[allow(non_camel_case_types)]
pub type ndarray = crate::_src::core::CoreIrValue;

pub use lax_numpy::*;

pub const NUMPY_PUBLIC_MODULES: &[&str] = &["fft", "linalg"];

pub fn has_numpy_module(name: &str) -> bool {
    NUMPY_PUBLIC_MODULES.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
