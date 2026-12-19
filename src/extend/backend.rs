//! Public `jax.extend.backend` namespace re-exporting `jax._src.xla_bridge`.

pub use crate::_src::xla_bridge::{
    PJRT_PLUGIN_PATH_ENV, PjrtBackend, XlaBridgeError, default_backend,
    default_backend_plugin_path, device_count, devices, load_pjrt_backend, local_device_count,
    local_devices, process_index,
};
