//! Port of `jax/pallas/fuser.py` (fusion pipeline options).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FuserOptions {
    pub enable_fusion: bool,
}
