//! Public `jax.interpreters.xla` facade (re-exporting XLA bridge helpers).
pub use crate::_src::xla_bridge::{
    BackendFactory, BackendRegistration, BackendRegistry, PjrtBackend, PjrtPluginConfig,
    XlaBridgeError, default_backend_plugin_path, device_count, devices, get_pjrt_plugin_config,
    host_count, host_id, host_ids, local_device_count, local_devices, parse_pjrt_plugin_config,
    parse_pjrt_plugin_names_and_library_paths, process_index, resolve_pjrt_plugin_config,
};
