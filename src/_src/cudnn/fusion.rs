//! Port of `jax/_src/cudnn/fusion.py`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FusionOptions {
    pub allow_reorder: bool,
}
