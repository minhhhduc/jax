//! Contract facade for the active `docs/debugging` directory.

pub use crate::_src::checkify::{
    all_checks, automatic_checks, check, check_error, checkify, debug_check, div_checks,
    float_checks, index_checks, nan_checks, user_checks, CheckifyContext, CheckifyError,
    CheckifyException, Error, ErrorCategory, JaxRuntimeError,
};
pub use crate::_src::debugger::core::{
    breakpoint, current_debuggers, get_debugger, register_debugger, try_register_debugger,
    DebuggerBindings, DebuggerCallback, DebuggerFrame, DebuggerFrameInfo,
};
pub use crate::_src::debugging::{
    debug_callback, debug_effect, debug_log, debug_print, ordered_debug_effect,
    register_debug_effects, registered_debug_effect_sets, DebugCallbackSpec, DebugEffect,
    DebugHostCallback, DebugPrintSpec, OrderedDebugEffect,
};
pub use crate::_src::xla_metadata::{
    canonicalize_metadata, clear_xla_metadata, current_xla_metadata, set_xla_metadata,
    validate_ad_metadata, MetadataValue, XlaMetadataGuard,
};
pub use crate::debug::{has_debug_export, DEBUG_PUBLIC_EXPORTS};

pub const DOCS_DEBUGGING: &[&str] = &[
    "checkify_guide.md",
    "flags.md",
    "index.md",
    "print_breakpoint.md",
    "slow_tracing_compilation.md",
    "xla_metadata.md",
];

pub const DEBUGGING_FLAGS: &[&str] = &[
    "jax_disable_jit",
    "jax_debug_nans",
    "jax_log_compiles",
    "jax_explain_cache_misses",
    "jax_dump_ir_to",
    "jax_dump_ir_modes",
];

pub const DOCS_DEBUGGING_EXPORTS: &[&str] = &[
    "jax.debug.print",
    "jax.debug.breakpoint",
    "jax.experimental.checkify.checkify",
    "jax.experimental.checkify.check",
    "jax.experimental.xla_metadata.set_xla_metadata",
    "jax.config.update",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DocsDebuggingContract {
    pub checkify_guide: bool,
    pub flags: bool,
    pub index: bool,
    pub print_breakpoint: bool,
    pub slow_tracing_compilation: bool,
    pub xla_metadata: bool,
}

pub const fn docs_debugging_contract() -> DocsDebuggingContract {
    DocsDebuggingContract {
        checkify_guide: true,
        flags: true,
        index: true,
        print_breakpoint: true,
        slow_tracing_compilation: true,
        xla_metadata: true,
    }
}

pub fn docs_debugging_exported(name: &str) -> bool {
    DOCS_DEBUGGING_EXPORTS.contains(&name)
}
