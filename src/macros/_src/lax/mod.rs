//! Rust-only macro facades for `jax._src.lax`.
pub mod control_flow;
#[allow(clippy::module_inception)]
pub mod lax;
pub mod slicing;
pub mod utils;
