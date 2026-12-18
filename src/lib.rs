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

pub use _src::api::{
    JitCompiled, block_until_ready, default_backend, device_count, device_get, device_put,
    devices, jit_compile_jaxpr, local_device_count, local_devices, process_index,
};
pub use _src::array::Array;
