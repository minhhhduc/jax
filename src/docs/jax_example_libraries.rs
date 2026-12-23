//! Contract facade for the active `example_libraries` README fence.

pub use crate::example_libraries::{optimizers, stax};

pub const JAX_EXAMPLE_LIBRARIES_DOCS: &[&str] = &["README.md"];
pub const JAX_EXAMPLE_LIBRARIES_EXPORTS: &[&str] = &[
    "jax.example_libraries.stax.serial",
    "jax.example_libraries.stax.Dense",
    "jax.example_libraries.optimizers.momentum",
    "jax.example_libraries.optimizers.get_params",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JaxExampleLibrariesContract {
    pub stax_networks: bool,
    pub optimizer_triples: bool,
}

pub const fn jax_example_libraries_contract() -> JaxExampleLibrariesContract {
    JaxExampleLibrariesContract {
        stax_networks: true,
        optimizer_triples: true,
    }
}

pub fn jax_example_libraries_exported(name: &str) -> bool {
    JAX_EXAMPLE_LIBRARIES_EXPORTS.contains(&name)
}
