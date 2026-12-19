//! Port of `jaxlib/plugin_support.py`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLibraryInfo {
    pub name: String,
    pub path: String,
}
