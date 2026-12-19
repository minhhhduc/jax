//! Port of `jax/experimental/topologies.py` (device topology descriptor).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopologyDescription {
    pub platform: String,
    pub device_count: usize,
}
