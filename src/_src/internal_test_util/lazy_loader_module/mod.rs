//! Lazy submodule fixture from `jax._src.internal_test_util.lazy_loader_module`.

use crate::_src::deprecations::AttributeLookupError;
use crate::_src::lazy_loader::LazyModuleSpec;

pub mod lazy_test_submodule;

pub const MODULE_NAME: &str = "jax._src.internal_test_util.lazy_loader_module";
pub const SUBMODULES: &[&str] = &["lazy_test_submodule"];

#[allow(non_upper_case_globals)]
pub const __all__: &[&str] = SUBMODULES;

/// Builds the source package's lazy-submodule catalog.
pub fn module_spec() -> LazyModuleSpec {
    LazyModuleSpec::attach(MODULE_NAME, SUBMODULES.iter().copied())
}

/// Returns the names exposed by the source package's `__dir__`.
pub fn __dir__() -> &'static [&'static str] {
    SUBMODULES
}

/// Resolves a known submodule or returns the source `AttributeError` contract.
pub fn __getattr__(name: &str) -> Result<&'static str, AttributeLookupError> {
    if SUBMODULES.contains(&name) {
        Ok("jax._src.internal_test_util.lazy_loader_module.lazy_test_submodule")
    } else {
        Err(AttributeLookupError::Missing {
            module: MODULE_NAME.to_owned(),
            name: name.to_owned(),
        })
    }
}

pub fn has_export(name: &str) -> bool {
    SUBMODULES.contains(&name)
}
