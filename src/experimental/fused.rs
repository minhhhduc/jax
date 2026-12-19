//! Port of `jax/experimental/fused.py` (fusion annotation metadata).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedOptions {
    pub out_spaces: Vec<String>,
}
