//! Public `jax.interpreters.xla` facade.

use crate::_src::core::CoreIrError;
pub use crate::_src::xla_bridge::{
    BackendFactory, BackendRegistration, BackendRegistry, PjrtBackend, PjrtPluginConfig,
    XlaBridgeError, default_backend_plugin_path, device_count, devices, get_pjrt_plugin_config,
    host_count, host_id, host_ids, local_device_count, local_devices, parse_pjrt_plugin_config,
    parse_pjrt_plugin_names_and_library_paths, process_index, resolve_pjrt_plugin_config,
};

/// Opaque backend client corresponding to `jaxlib._jax.Client`.
pub type Backend = jaxlib::pjrt_client::PjrtClient;

/// Names exported by the source `jax/interpreters/xla.py` module.
pub const XLA_PUBLIC_EXPORTS: &[&str] = &[
    "apply_primitive",
    "canonicalize_dtype_handlers",
    "Backend",
];

pub fn has_xla_export(name: &str) -> bool {
    XLA_PUBLIC_EXPORTS.contains(&name)
}

/// Primitive execution stays at the provider/native dispatch boundary.
pub fn apply_primitive(_primitive_name: &str) -> Result<(), CoreIrError> {
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.interpreters.xla.apply_primitive",
    })
}

/// Dtype handler registration is owned by the Rust dtype/provider registry.
pub fn canonicalize_dtype_handlers() -> Result<(), CoreIrError> {
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.interpreters.xla.canonicalize_dtype_handlers",
    })
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
