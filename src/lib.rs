//! Rust translation of JAX. Translation coverage is tracked in docs/migration.
pub extern crate inventory;
extern crate self as jax;
pub mod _src;
pub mod experimental;
pub mod extend;
pub mod macros;
pub mod monitoring;
pub mod numpy;
pub mod random;
pub mod scipy;
pub mod tree;
pub mod tree_util;
pub mod version;
