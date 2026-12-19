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

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.name.is_empty() {
            return Err("colocated spec name must be non-empty");
        }
        if self.num_devices == 0 {
            return Err("colocated spec requires at least one device");
        }
        Ok(())
    }
}

pub mod api;
pub mod func;
pub mod func_backend;
pub mod obj;
pub mod obj_backend;
pub mod serialization;
