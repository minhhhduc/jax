//! Public facade for `jax.debug`.

use crate::_src::core::CoreIrError;

pub use crate::_src::debugger::*;
pub use crate::_src::debugging::{
    DebugEffect, OrderedDebugEffect, debug_callback as callback, debug_log as log,
    debug_print as print,
};

pub const DEBUG_PUBLIC_EXPORTS: &[&str] = &[
    "callback",
    "print",
    "log",
    "DebugEffect",
    "OrderedDebugEffect",
    "visualize_array_sharding",
    "inspect_array_sharding",
    "visualize_sharding",
    "breakpoint",
];

pub fn has_debug_export(name: &str) -> bool {
    DEBUG_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
