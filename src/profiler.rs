//! Public facade for `jax.profiler`.

pub use crate::_src::profiler::*;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.profiler` facade.
pub const PROFILER_PUBLIC_EXPORTS: &[&str] = &[
    "ProfileData",
    "ProfileEvent",
    "ProfileLine",
    "ProfileOptions",
    "ProfilePlane",
    "ProfileSession",
    "StepTraceAnnotation",
    "TraceAnnotation",
    "annotate_function",
    "device_memory_profile",
    "export_profile_data",
    "register_subprocess",
    "save_device_memory_profile",
    "start_server",
    "start_trace",
    "stop_server",
    "stop_trace",
    "trace",
];

pub fn has_profiler_export(name: &str) -> bool {
    PROFILER_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
