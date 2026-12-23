//! Contract facade for `docs/notebooks/autodiff_remat.ipynb`.

pub use crate::_src::ad_checkpoint::{
    checkpoint_dots, checkpoint_dots_with_no_batch_dims, checkpoint_name, checkpoint_name_fwd,
    checkpoint_name3, dots_saveable, dots_with_no_batch_dims_saveable,
    everything_saveable, nothing_saveable, offload_dot_with_no_batch_dims,
    save_and_offload_only_these_names, save_any_names_but_these, save_anything_except_these_names,
    save_from_both_policies, save_only_these_names, PolicyCall, RematPolicy,
};
pub use crate::_src::interpreters::remat::{remat_bind, remat_p};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "checkpoint", "remat", "checkpoint_policies", "checkpoint_name", "print_saved_residuals",
    "grad", "vjp", "make_jaxpr",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub checkpoint_binding: bool,
    pub save_policies: bool,
    pub named_residuals: bool,
    pub forward_reverse_ad: bool,
    pub nested_checkpointing: bool,
    pub native_recomputation_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        checkpoint_binding: true,
        save_policies: true,
        named_residuals: true,
        forward_reverse_ad: true,
        nested_checkpointing: true,
        native_recomputation_boundary: true,
    }
}
