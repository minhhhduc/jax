//! Port of `jax/experimental/topologies.py` (device topology descriptor).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopologyDescription {
    pub platform: String,
    pub device_count: usize,
}

impl TopologyDescription {
    pub fn new(platform: impl Into<String>, device_count: usize) -> Self {
        Self {
            platform: platform.into(),
            device_count,
        }
    }

    pub fn supports_sharding(&self, num_shards: usize) -> bool {
        num_shards > 0 && self.device_count >= num_shards && self.device_count % num_shards == 0
    }
}
