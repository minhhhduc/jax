//! Public `jax.extend.backend` namespace re-exporting `jax._src.xla_bridge`.

pub use crate::_src::xla_bridge::{
    BackendFactory, BackendRegistration, BackendRegistry, PJRT_NAMES_AND_LIBRARY_PATHS_ENV,
    PJRT_PLUGIN_PATH_ENV, PjrtBackend, PjrtPluginConfig, XlaBridgeError, default_backend,
    default_backend_plugin_path, device_count, devices, get_pjrt_plugin_config, host_count,
    host_id, host_ids, load_pjrt_backend, local_device_count, local_devices,
    parse_pjrt_plugin_config, parse_pjrt_plugin_names_and_library_paths, process_index,
    resolve_pjrt_plugin_config,
};
