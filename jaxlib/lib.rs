//! Python-free Rust bindings for the portions of `jaxlib` that have a stable
//! native ABI.
//!
//! The PJRT modules contain the versioned API-table prefix, loader, and the
//! audited native error transport. They deliberately do not select a plugin
//! or expose a fake/default backend.

pub mod cache;
pub mod cpu_feature_guard;
pub mod cuda;
pub mod _jax;
pub mod _sdy_mpmd;
pub mod _ifrt_proxy;
pub mod _pretty_printer;
pub mod _pathways;
pub mod _xla;
pub mod backport_stubs;
pub mod config;
pub mod cpu;
pub mod cpu_sparse;
pub mod gpu_common_utils;
pub mod gpu_linalg;
pub mod gpu_prng;
pub mod gpu_rnn;
pub mod gpu_solver;
pub mod gpu_sparse;
pub mod gpu_triton;
pub mod guard;
pub mod init;
pub mod lapack;
pub mod mlir;
pub mod mosaic;
pub mod pjrt_buffer;
pub mod pjrt_c_api;
pub mod ffi_c_api;
pub mod pjrt_client;
pub mod pjrt_error;
pub mod pjrt_event;
pub mod pjrt_executable;
pub mod pjrt_loader;
pub mod pjrt_memory;
pub mod pjrt_plugin;
pub mod plugin_support;
pub mod python_compat;
pub mod setup;
pub mod test_exceptions;
pub mod tools;
pub mod thunky;
pub mod triton;
pub mod utils;
pub mod weakref_lru_cache;
pub mod xla_client;
