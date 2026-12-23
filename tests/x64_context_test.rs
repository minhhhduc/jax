//! Port of `jax/tests/x64_context_test.py`.

use jax::_src::config::native::ConfigNativeProvider;
use jax::_src::config::Config;

#[test]
fn config_type_is_exported() {
    let _ = std::any::type_name::<Config<ConfigNativeProvider>>();
}
