//! Port of `jaxlib/plugin_support.py`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLibraryInfo {
    pub name: String,
    pub path: String,
}

pub const CUDA_PLUGIN_MODULES: &[&str] = &["jax_cuda13_plugin", "jax_cuda12_plugin"];
pub const ROCM_PLUGIN_MODULES: &[&str] =
    &["jax_rocm10_plugin", "jax_rocm7_plugin", "jax_rocm60_plugin"];
pub const ONEAPI_PLUGIN_MODULES: &[&str] = &["jax_oneapi_plugin"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginSupportError {
    UnknownPlugin(String),
    UnableToParseVersion(String),
}

impl std::fmt::Display for PluginSupportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownPlugin(name) => write!(f, "Unknown plugin: {name}"),
            Self::UnableToParseVersion(version) => {
                write!(f, "Unable to parse version string '{version}'")
            }
        }
    }
}

impl std::error::Error for PluginSupportError {}

pub const PLUGIN_SUPPORT_PUBLIC_EXPORTS: &[&str] = &[
    "import_from_plugin",
    "check_plugin_version",
    "maybe_import_plugin_submodule",
];

pub fn has_plugin_support_export(name: &str) -> bool {
    PLUGIN_SUPPORT_PUBLIC_EXPORTS.contains(&name)
}

pub fn plugin_module_names(plugin_name: &str) -> Result<&'static [&'static str], PluginSupportError> {
    match plugin_name {
        "cuda" => Ok(CUDA_PLUGIN_MODULES),
        "rocm" => Ok(ROCM_PLUGIN_MODULES),
        "oneapi" => Ok(ONEAPI_PLUGIN_MODULES),
        other => Err(PluginSupportError::UnknownPlugin(other.to_owned())),
    }
}

fn parse_version_prefix(version: &str) -> Result<Vec<u64>, PluginSupportError> {
    let prefix: String = version
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let prefix = prefix.trim_end_matches('.');
    if prefix.is_empty() {
        return Err(PluginSupportError::UnableToParseVersion(version.to_owned()));
    }
    prefix
        .split('.')
        .map(|part| {
            part.parse::<u64>()
                .map_err(|_| PluginSupportError::UnableToParseVersion(version.to_owned()))
        })
        .collect()
}

pub fn check_plugin_version(
    plugin_name: &str,
    jaxlib_version: &str,
    plugin_version: &str,
) -> Result<bool, PluginSupportError> {
    if ROCM_PLUGIN_MODULES.iter().any(|name| plugin_name.contains(name)) {
        return Ok(true);
    }
    Ok(parse_version_prefix(jaxlib_version)? == parse_version_prefix(plugin_version)?)
}
