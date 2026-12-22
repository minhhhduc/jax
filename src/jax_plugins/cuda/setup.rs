//! CUDA PJRT wheel metadata.

pub fn project_name(cuda_version: &str) -> String {
    format!("jax-cuda{cuda_version}-pjrt")
}

pub fn package_name(cuda_version: &str) -> String {
    format!("jax_plugins.xla_cuda{cuda_version}")
}

pub fn entry_point(cuda_version: &str) -> String {
    format!("xla_cuda{cuda_version} = jax_plugins.xla_cuda{cuda_version}")
}

pub const PACKAGE_DATA: &[&str] = &["xla_cuda_plugin.so"];

pub const HAS_EXT_MODULES: bool = true;
