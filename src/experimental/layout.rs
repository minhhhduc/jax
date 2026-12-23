//! Port of `jax/experimental/layout.py`.
pub use crate::_src::layout::*;

/// Native-boundary descriptor emitted by `with_layout_constraint`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutConstraint<T> {
    pub value: T,
    pub layout: Layout,
}

/// Preserve the requested layout as a frontend constraint for the native path.
pub fn with_layout_constraint<T>(value: T, layout: Layout) -> LayoutConstraint<T> {
    LayoutConstraint { value, layout }
}
