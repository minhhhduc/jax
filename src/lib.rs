//! Rust translation of JAX. Translation coverage is tracked in docs/migration.
pub extern crate inventory;
extern crate self as jax;
pub mod _src;
pub mod ad_checkpoint;
pub mod api_util;
pub mod avals;
pub mod collect_profile;
pub mod config;
pub mod core;
pub mod custom_batching;
pub mod custom_derivatives;
pub mod debug;
pub mod distributed;
pub mod dlpack;
pub mod dtypes;
pub mod errors;
pub mod example_libraries;
pub mod experimental;
pub mod export;
pub mod extend;
pub mod ffi;
pub mod flatten_util;
pub mod image;
pub mod interpreters;
pub mod lax;
pub mod macros;
pub mod monitoring;
pub mod nn;
pub mod numpy;
pub mod ops;
pub mod pallas;
pub mod profiler;
pub mod random;
pub mod r#ref;
pub mod scipy;
pub mod sharding;
pub mod stages;
pub mod test_util;
pub mod tools;
pub mod tree;
pub mod tree_util;
pub mod typing;
pub mod version;

pub use _src::api::{
    JitCompiled, block_until_ready, default_backend, device_count, device_get, device_put,
    devices, jit_compile_jaxpr, local_device_count, local_devices, process_index,
};
pub use _src::array::Array;
