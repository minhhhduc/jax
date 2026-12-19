//! Port of `jax/experimental/colocated_python/`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColocatedSpec {
    pub name: String,
    pub num_devices: usize,
}

impl ColocatedSpec {
    pub fn new(name: impl Into<String>, num_devices: usize) -> Self {
        Self {
            name: name.into(),
            num_devices,
        }
    }
}
