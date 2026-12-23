//! Port of `jax/experimental/topologies.py` (device topology descriptor).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Exact mapping from upstream `_DEVICE_KIND_TO_TOPOLOGY`.
pub const DEVICE_KIND_TO_TOPOLOGY: &[(&str, (&str, &str))] = &[
    ("TPU v2", ("v2=1x1", "tpu")),
    ("TPU v3", ("v3=1x1", "tpu")),
    ("TPU v4 lite", ("v4 lite=1x1", "tpu")),
    ("TPU v4", ("v4=1x1x1", "tpu")),
    ("TPU v5 lite", ("v5e=1x1", "tpu")),
    ("TPU v5e", ("v5e=1x1", "tpu")),
    ("TPU v5", ("v5p=1x1x1", "tpu")),
    ("TPU v5p", ("v5p=1x1x1", "tpu")),
    ("TPU v6 lite", ("v6e=1x1", "tpu")),
    ("TPU v6e", ("v6e=1x1", "tpu")),
    ("TPU7x", ("tpu7x=1x1x1", "tpu")),
];

/// Resolves `(topology_name, platform)` for `_get_compile_only_device`.
pub fn compile_only_device_spec(device_kind: &str) -> Result<(&'static str, &'static str), CoreIrError> {
    DEVICE_KIND_TO_TOPOLOGY
        .iter()
        .find(|(kind, _)| *kind == device_kind)
        .map(|(_, spec)| *spec)
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Unsupported device_kind: {device_kind}"),
            ))
        })
}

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

    pub fn validate_mesh_contract(
        &self,
        mesh_shape: &[usize],
        axis_names: &[String],
        _contiguous_submeshes: bool,
    ) -> Result<(), CoreIrError> {
        if mesh_shape.is_empty() || mesh_shape.iter().any(|&size| size == 0) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "mesh_shape must contain positive dimensions",
            )));
        }
        if mesh_shape.len() != axis_names.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "mesh_shape and axis_names must have the same rank",
            )));
        }
        let required = mesh_shape.iter().try_fold(1usize, |value, &size| value.checked_mul(size));
        if required != Some(self.device_count) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "mesh_shape must use every topology device exactly once",
            )));
        }
        Ok(())
    }
}
