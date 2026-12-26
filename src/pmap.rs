//! `jax.pmap` contract layer (options, call contract, axis validation).
//!
//! The port exposes upstream's validated contract surface; the multi-device
//! execution path itself lives behind the PJRT backend.
pub use crate::_src::pmap::*;
