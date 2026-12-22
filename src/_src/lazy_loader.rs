//! Port of `jax/_src/lazy_loader.py` (static submodule catalog for lazy APIs).

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LazyLoaderError {
    pub package_name: String,
    pub name: String,
}

impl fmt::Display for LazyLoaderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "module '{}' has no attribute '{}'",
            self.package_name, self.name
        )
    }
}

impl std::error::Error for LazyLoaderError {}

/// Static equivalent of `lazy_loader.attach(package_name, submodules)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LazyModuleSpec {
    pub package_name: String,
    pub submodules: Vec<String>,
}

impl LazyModuleSpec {
    pub fn attach<I, S>(package_name: impl Into<String>, submodules: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            package_name: package_name.into(),
            submodules: submodules.into_iter().map(Into::into).collect(),
        }
    }

    pub fn dir(&self) -> &[String] {
        &self.submodules
    }

    pub fn contains(&self, name: &str) -> bool {
        self.submodules.iter().any(|s| s == name)
    }

    /// Resolve a known lazy attribute to its qualified module path.
    pub fn getattr(&self, name: &str) -> Result<String, LazyLoaderError> {
        if self.contains(name) {
            Ok(format!("{}.{}", self.package_name, name))
        } else {
            Err(LazyLoaderError {
                package_name: self.package_name.clone(),
                name: name.to_owned(),
            })
        }
    }

    pub fn all(&self) -> &[String] {
        self.dir()
    }
}
