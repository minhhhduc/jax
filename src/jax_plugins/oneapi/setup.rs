//! oneAPI PJRT wheel metadata.

pub const PROJECT_NAME: &str = "jax-oneapi-pjrt";
pub const PACKAGE_NAME: &str = "jax_plugins.xla_oneapi";
pub const HAS_EXT_MODULES: bool = true;
pub const ENTRY_POINT: &str = "xla_oneapi = jax_plugins.xla_oneapi";
pub const PACKAGE_DATA: &[&str] = &["xla_oneapi_plugin.so"];
