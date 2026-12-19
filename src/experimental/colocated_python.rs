//! Port of `jax/experimental/colocated_python/`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColocatedSpec {
    pub name: String,
    pub num_devices: usize,
}
