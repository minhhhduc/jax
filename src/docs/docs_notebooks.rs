//! Aggregate contract facade for the active `docs/notebooks` directory.

pub use crate::docs::notebooks::{
    autodiff_remat, cute_dsl_jax, shard_map, Common_Gotchas_in_JAX,
    Custom_derivative_rules_for_Python_code, Writing_custom_interpreters_in_Jax,
};

pub const DOCS_NOTEBOOKS: &[&str] = &[
    "Common_Gotchas_in_JAX.ipynb",
    "Custom_derivative_rules_for_Python_code.ipynb",
    "Writing_custom_interpreters_in_Jax.ipynb",
    "autodiff_remat.ipynb",
    "cute_dsl_jax.ipynb",
    "shard_map.ipynb",
];

pub const DOCS_NOTEBOOKS_EXPORTS: &[&str] = &[
    "jit",
    "custom_jvp",
    "custom_vjp",
    "checkpoint",
    "cute.kernel",
    "cutlass_call",
    "shard_map",
    "Primitive.bind",
    "make_jaxpr",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DocsNotebooksContract {
    pub common_gotchas: bool,
    pub custom_derivatives: bool,
    pub custom_interpreters: bool,
    pub autodiff_remat: bool,
    pub cute_dsl: bool,
    pub shard_map: bool,
}

pub const fn docs_notebooks_contract() -> DocsNotebooksContract {
    DocsNotebooksContract {
        common_gotchas: true,
        custom_derivatives: true,
        custom_interpreters: true,
        autodiff_remat: true,
        cute_dsl: true,
        shard_map: true,
    }
}

pub fn docs_notebooks_exported(name: &str) -> bool {
    DOCS_NOTEBOOKS_EXPORTS.contains(&name)
}
