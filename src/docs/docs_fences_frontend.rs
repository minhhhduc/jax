//! Contract facade for the active docs fence frontend-boundary batch.

pub use crate::_src::api::{
    jit_compile_jaxpr, jit_compile_jaxpr_with_options, JitCompiled,
    validate_device_put_options,
};
pub use crate::_src::api_util::{donation_vector, rebase_donate_argnums};
pub use crate::_src::callback::{
    debug_callback, io_callback, pure_callback, CallbackDescriptor, CallbackKind, CallbackSpec,
    HostCallback,
};
pub use crate::_src::ffi::{
    lookup_ffi_target, register_ffi_target, register_ffi_target_default, FfiCallDescriptor,
    FfiCallOptions, DEFAULT_FFI_PLATFORM,
};
pub use crate::_src::lax::control_flow::{
    conditionals::{cond, switch},
    loops::{fori_loop, scan, while_loop},
};
pub use crate::experimental::profiler::{
    get_profiled_instructions_proto, start_trace, ProfileOptions, ProfileSession,
};
pub use crate::ffi::{has_ffi_export, FFI_PUBLIC_EXPORTS};
pub use crate::pallas::{debug_check, enable_debug_checks, has_pallas_export, PALLAS_PUBLIC_EXPORTS};

pub const DOCS_FENCES_FRONTEND: &[&str] = &[
    "docs_aot.md",
    "docs_buffer_donation.md",
    "docs_control-flow.md",
    "docs_external-callbacks.md",
    "docs_ffi.md",
    "docs_gpu_performance_tips.md",
    "docs_internals/docs_internals_constants.md",
    "jax_experimental/jax_experimental_pallas_g3doc_debugging.md",
];

pub const DOCS_FENCES_FRONTEND_EXPORTS: &[&str] = &[
    "jax.jit.trace.lower.compile",
    "donate_argnums",
    "jax.lax.cond",
    "jax.pure_callback",
    "jax.ffi.register_ffi_target",
    "jax.profiler.start_trace",
    "pl.debug_check",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DocsFencesFrontendContract {
    pub aot: bool,
    pub buffer_donation: bool,
    pub control_flow: bool,
    pub external_callbacks: bool,
    pub ffi: bool,
    pub gpu_performance_tips: bool,
    pub internals_constants: bool,
    pub pallas_debugging: bool,
}

pub const fn docs_fences_frontend_contract() -> DocsFencesFrontendContract {
    DocsFencesFrontendContract {
        aot: true,
        buffer_donation: true,
        control_flow: true,
        external_callbacks: true,
        ffi: true,
        gpu_performance_tips: true,
        internals_constants: true,
        pallas_debugging: true,
    }
}

pub fn docs_fences_frontend_exported(name: &str) -> bool {
    DOCS_FENCES_FRONTEND_EXPORTS.contains(&name)
}
