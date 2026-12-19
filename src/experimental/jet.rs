//! Port of `jax/experimental/jet.py` (Taylor-mode AD order descriptor).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JetOrder {
    pub order: usize,
}
