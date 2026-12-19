//! Port of `jax/experimental/overlap.py` (compute/communication overlap config).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OverlapOptions {
    pub enabled: bool,
}
