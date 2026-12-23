//! Rust-only macro facades.
//!
//! Procedural macros are implemented in the separate `jax-macros` crate. This
//! module mirrors the translated API namespace while keeping bang macros in a
//! distinct Rust-only path from attribute macros.

pub mod _src;
pub mod extend;
pub mod numpy;
pub mod scipy;
