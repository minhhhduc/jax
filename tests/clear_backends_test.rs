//! Port of `jax/tests/clear_backends_test.py`.

use jax::_src::xla_bridge::{default_backend_plugin_path, PjrtBackend};

#[test]
fn backend_discovery_surface_is_callable() {
    let _ = default_backend_plugin_path();
    let _ = std::any::type_name::<PjrtBackend>();
}
