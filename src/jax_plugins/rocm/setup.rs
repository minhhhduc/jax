//! ROCm PJRT wheel metadata.

pub fn project_name(rocm_version: &str) -> String {
    format!("jax-rocm{rocm_version}-pjrt")
}

pub fn package_name(rocm_version: &str) -> String {
    format!("jax_plugins.xla_rocm{rocm_version}")
}

pub fn entry_point(rocm_version: &str) -> String {
    format!("xla_rocm{rocm_version} = jax_plugins.xla_rocm{rocm_version}")
}

pub fn description(version: &str) -> String {
    format!("JAX XLA PJRT Plugin for AMD GPUs (ROCm:{version})")
}

pub const PACKAGE_DATA: &[&str] = &["xla_rocm_plugin.so"];
