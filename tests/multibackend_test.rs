//! Port of `jax/tests/multibackend_test.py`.

use jax::_src::xla_bridge::default_backend_plugin_path;

#[test]
fn default_backend_plugin_lookup_succeeds() {
    let _ = default_backend_plugin_path();
}
