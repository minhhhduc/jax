//! Public `jax.interpreters.xla` facade (re-exporting XLA bridge helpers).
pub use crate::_src::xla_bridge::{
    PjrtBackend, XlaBridgeError, default_backend_plugin_path, device_count, devices,
    local_device_count, local_devices, process_index,
};
