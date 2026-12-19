//! Port of `jax/_src/lazy_loader.py` (static submodule catalog for lazy APIs).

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
}
