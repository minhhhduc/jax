//! Contract facade for `docs/notebooks/layout.ipynb`.

pub use crate::experimental::layout::{
    with_layout_constraint, AutoLayoutSingleton, Format, Layout, LayoutConstraint, LayoutMode,
    AUTO_LAYOUT,
};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "Layout", "Format", "AUTO_LAYOUT", "with_layout_constraint", "explicit_layout",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub inferred_layouts: bool,
    pub committed_formats: bool,
    pub layout_constraints: bool,
    pub native_lowering_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        inferred_layouts: true,
        committed_formats: true,
        layout_constraints: true,
        native_lowering_boundary: true,
    }
}
