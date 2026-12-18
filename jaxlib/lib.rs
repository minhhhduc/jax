//! Python-free Rust bindings for the portions of `jaxlib` that have a stable
//! native ABI.
//!
//! The PJRT modules contain the versioned API-table prefix, loader, and the
//! audited native error transport. They deliberately do not select a plugin
//! or expose a fake/default backend.

pub mod cache;
pub mod config;

pub mod guard;
pub mod pjrt_buffer;
pub mod pjrt_c_api;
pub mod pjrt_client;
pub mod pjrt_error;
pub mod pjrt_event;
pub mod pjrt_executable;
pub mod pjrt_loader;
pub mod pjrt_memory;
pub mod pjrt_plugin;
pub mod python_compat;
pub mod xla_client;
