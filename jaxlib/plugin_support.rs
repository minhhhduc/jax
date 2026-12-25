//! Port of `jaxlib/plugin_support.py`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLibraryInfo {
    pub name: String,
    pub path: String,
}

/// A plugin submodule selected by the Python loader contract.
///
/// The actual dynamic import remains a native/package-loader boundary; this
/// value carries the resolved names without pretending to load a library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginSubmodule {
    pub plugin_module: String,
    pub submodule_name: String,
    pub version: Option<String>,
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
        "cuda" => Ok(&[".cuda", "jax_cuda13_plugin", "jax_cuda12_plugin"]),
        "rocm" => Ok(&[
            ".rocm",
            "jax_rocm10_plugin",
            "jax_rocm7_plugin",
            "jax_rocm60_plugin",
        ]),
        "oneapi" => Ok(&[".oneapi", "jax_oneapi_plugin"]),
        other => Err(PluginSupportError::UnknownPlugin(other.to_owned())),
    }
}

fn parse_version_prefix(version: &str) -> Result<Vec<String>, PluginSupportError> {
    // Matches upstream regex `^\d+(\.\d+)*`: stop at the first incomplete/non-digit component.
    let mut parts = Vec::new();
    for segment in version.split('.') {
        let digits: String = segment
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if digits.is_empty() {
            break;
        }
        let normalized = digits.trim_start_matches('0');
        parts.push(if normalized.is_empty() {
            "0".to_owned()
        } else {
            normalized.to_owned()
        });
        if digits.len() != segment.len() {
            break;
        }
    }
    if parts.is_empty() {
        return Err(PluginSupportError::UnableToParseVersion(version.to_owned()));
    }
    Ok(parts)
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

/// Resolve an installed submodule using the same ordered candidates as JAX.
/// `installed` is supplied by the package/native loader instead of importing
/// Python modules.
pub fn maybe_import_plugin_submodule(
    plugin_module_names: &[&str],
    submodule_name: &str,
    check_version: bool,
    jaxlib_version: &str,
    installed: &[PluginSubmodule],
) -> Result<Option<PluginSubmodule>, PluginSupportError> {
    for module_name in plugin_module_names {
        let Some(candidate) = installed.iter().find(|candidate| {
            candidate.plugin_module == *module_name
                && candidate.submodule_name == submodule_name
        }) else {
            continue;
        };
        if !check_version {
            return Ok(Some(candidate.clone()));
        }
        let Some(plugin_version) = candidate.version.as_deref() else {
            return Ok(Some(candidate.clone()));
        };
        if check_plugin_version(module_name, jaxlib_version, plugin_version)? {
            return Ok(Some(candidate.clone()));
        }
    }
    Ok(None)
}

/// Resolve a submodule from one of the known plugin families.
pub fn import_from_plugin(
    plugin_name: &str,
    submodule_name: &str,
    check_version: bool,
    jaxlib_version: &str,
    installed: &[PluginSubmodule],
) -> Result<Option<PluginSubmodule>, PluginSupportError> {
    let candidates = plugin_module_names(plugin_name)?;
    maybe_import_plugin_submodule(
        candidates,
        submodule_name,
        check_version,
        jaxlib_version,
        installed,
    )
}
