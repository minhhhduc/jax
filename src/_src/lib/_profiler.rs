//! Native profiler binding surface from `jax/_src/lib/_profiler.pyi`.
//!
//! The implementation stays in the Python-free profiler/native provider;
//! this module preserves the source import path without emulating native work.

pub use crate::_src::profiler::{
    ProfileData, ProfileOptions, ProfileSession, active_server_port, clear_metadata, set_metadata,
    start_server, start_trace, stop_server,
};
