//! Rust-only macro facades.
//!
//! Procedural macros are implemented in the separate `jax-macros` crate. This
//! module mirrors the translated API namespace while keeping bang macros in a
//! distinct Rust-only path from attribute macros.

pub mod _src;

pub use jax_macros::{
    custom_jvp as custom_jvp_attr, custom_vjp as custom_vjp_attr, jit as jit_attr,
};
