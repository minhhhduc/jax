//! Port of `jax/experimental/colocated_python/`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColocatedSpec {
    pub name: String,
    pub num_devices: usize,
}

/// Native-boundary parameters for one colocated Python call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColocatedCallDescriptor {
    pub name: String,
    pub input_count: usize,
    pub output_count: usize,
    pub device_ids: Vec<u64>,
}

impl ColocatedCallDescriptor {
    pub fn new(
        name: impl Into<String>,
        input_count: usize,
        output_count: usize,
        device_ids: impl IntoIterator<Item = u64>,
    ) -> Self {
        Self {
            name: name.into(),
            input_count,
            output_count,
            device_ids: device_ids.into_iter().collect(),
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.name.is_empty() {
            return Err("colocated call name must be non-empty");
        }
        if self.device_ids.is_empty() {
            return Err("colocated call requires at least one device");
        }
        if self.device_ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("colocated call device IDs must be unique");
        }
        Ok(())
    }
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
