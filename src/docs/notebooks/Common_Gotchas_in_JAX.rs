//! Contract facade for `docs/notebooks/Common_Gotchas_in_JAX.ipynb`.

pub use crate::_src::api::validate_vmap_axis_size;
pub use crate::_src::tree_util::{tree_all, tree_flatten, tree_map, tree_structure, tree_unflatten};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "jit", "lax", "make_jaxpr", "tree_util", "jnp.at", "static_argnums", "dtype",
    "pure_functions",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub tracing_and_cache_boundaries: bool,
    pub immutable_updates: bool,
    pub static_arguments: bool,
    pub rusttree_registration: bool,
    pub control_flow_tracing: bool,
    pub dtype_and_shape_rules: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        tracing_and_cache_boundaries: true,
        immutable_updates: true,
        static_arguments: true,
        rusttree_registration: true,
        control_flow_tracing: true,
        dtype_and_shape_rules: true,
    }
}
