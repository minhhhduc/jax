//! Python-free frontend contracts for optional PJRT plugin packages.

use std::path::PathBuf;

pub mod cuda;
pub mod oneapi;
pub mod rocm;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginRegistration {
    pub name: &'static str,
    pub priority: i32,
    pub library_path: PathBuf,
    pub platform_name: &'static str,
}

pub(crate) fn registration(
    name: &'static str,
    library_path: PathBuf,
    platform_name: &'static str,
) -> PluginRegistration {
    PluginRegistration { name, priority: 500, library_path, platform_name }
}
