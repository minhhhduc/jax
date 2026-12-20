//! Sharding abstractions built on [`Mesh`] and [`PartitionSpec`]
//! (upstream `jax/_src/sharding.py` and `sharding_impls.py`).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::mesh::{Mesh, MeshDevice};
use crate::_src::partition_spec::{Partition, PartitionSpec};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Base interface for JAX shardings.
pub trait Sharding {
    /// Number of devices covered by this sharding.
    fn num_devices(&self) -> usize;

    /// Optional memory kind (e.g. `"device"`, `"pinned_host"`).
    fn memory_kind(&self) -> Option<&str>;

    /// Compute the per-device shard shape for a given global tensor shape.
    fn shard_shape(&self, global_shape: &[usize]) -> Result<Vec<usize>, CoreIrError>;

    /// Return whether this sharding is fully replicated across all devices.
    fn is_fully_replicated(&self) -> bool;

    /// Return whether this sharding covers only a single addressable device.
    fn is_fully_addressable(&self) -> bool;
}

/// A sharding that places an entire array on a single device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SingleDeviceSharding<D> {
    device: D,
    memory_kind: Option<String>,
}

impl<D> SingleDeviceSharding<D> {
    /// Construct a single-device sharding on `device`.
    pub fn new(device: D, memory_kind: Option<String>) -> Self {
        Self {
            device,
            memory_kind,
        }
    }

    /// Return the owning device.
    pub fn device(&self) -> &D {
        &self.device
    }

    /// Return a new [`SingleDeviceSharding`] with an updated memory kind.
    pub fn with_memory_kind(&self, memory_kind: Option<String>) -> Self
    where
        D: Clone,
    {
        Self {
            device: self.device.clone(),
            memory_kind,
        }
    }
}

impl<D: MeshDevice> Sharding for SingleDeviceSharding<D> {
    fn num_devices(&self) -> usize {
        1
    }

    fn memory_kind(&self) -> Option<&str> {
        self.memory_kind.as_deref()
    }

    fn shard_shape(&self, global_shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        Ok(global_shape.to_vec())
    }

    fn is_fully_replicated(&self) -> bool {
        true
    }

    fn is_fully_addressable(&self) -> bool {
        self.device.is_local()
    }
}

/// A sharding defined by a [`Mesh`] and a [`PartitionSpec`].
#[derive(Clone, Debug)]
pub struct NamedSharding<D> {
    mesh: Mesh<D>,
    spec: Arc<PartitionSpec>,
    memory_kind: Option<String>,
}

impl<D> NamedSharding<D> {
    /// Construct a [`NamedSharding`] from a mesh and partition spec.
    pub fn new(
        mesh: Mesh<D>,
        spec: Arc<PartitionSpec>,
        memory_kind: Option<String>,
    ) -> Result<Self, CoreIrError> {
        let axis_names = mesh.axis_names();
        for entry in spec.iter().map_err(CoreIrError::Source)? {
            for axis in entry_axes(entry) {
                if !axis_names.iter().any(|name| name == axis) {
                    return Err(value_error(format!(
                        "PartitionSpec references unknown mesh axis '{axis}'"
                    )));
                }
            }
        }
        Ok(Self {
            mesh,
            spec,
            memory_kind,
        })
    }

    /// Return the underlying [`Mesh`].
    pub fn mesh(&self) -> &Mesh<D> {
        &self.mesh
    }

    /// Return the underlying [`PartitionSpec`].
    pub fn spec(&self) -> &PartitionSpec {
        &self.spec
    }

    /// Return a new [`NamedSharding`] with an updated memory kind.
    pub fn with_memory_kind(&self, memory_kind: Option<String>) -> Self
    where
        D: Clone,
    {
        Self {
            mesh: self.mesh.clone(),
            spec: Arc::clone(&self.spec),
            memory_kind,
        }
    }

    fn axis_size(&self, axis: &str) -> Result<usize, CoreIrError> {
        let idx = self
            .mesh
            .axis_names()
            .iter()
            .position(|name| name == axis)
            .ok_or_else(|| value_error(format!("unknown mesh axis '{axis}'")))?;
        Ok(self.mesh.devices().shape()[idx])
    }
}

fn entry_axes(entry: &Partition) -> Vec<&str> {
    match entry {
        Partition::None | Partition::Unconstrained => Vec::new(),
        Partition::Axis(name) => vec![name.as_str()],
        Partition::Axes(names) => names.iter().map(String::as_str).collect(),
    }
}

impl<D: MeshDevice> Sharding for NamedSharding<D> {
    fn num_devices(&self) -> usize {
        self.mesh.size()
    }

    fn memory_kind(&self) -> Option<&str> {
        self.memory_kind.as_deref()
    }

    fn shard_shape(&self, global_shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let mut out = global_shape.to_vec();
        if self.spec.len() > global_shape.len() {
            return Err(value_error(format!(
                "PartitionSpec rank {} exceeds global array rank {}",
                self.spec.len(),
                global_shape.len()
            )));
        }
        let entries = self.spec.iter().map_err(CoreIrError::Source)?;
        for (dim_idx, entry) in entries.enumerate() {
            let mut factor = 1usize;
            for axis in entry_axes(entry) {
                factor = factor
                    .checked_mul(self.axis_size(axis)?)
                    .ok_or_else(|| value_error("mesh axis product overflow"))?;
            }
            if factor == 0 {
                return Err(value_error("sharding factor must be positive"));
            }
            if out[dim_idx] % factor != 0 {
                return Err(value_error(format!(
                    "global dimension {dim_idx} size {} is not divisible by sharding factor {factor}",
                    out[dim_idx]
                )));
            }
            out[dim_idx] /= factor;
        }
        Ok(out)
    }

    fn is_fully_replicated(&self) -> bool {
        self.spec
            .iter()
            .map(|mut it| it.all(|entry| entry_axes(entry).is_empty()))
            .unwrap_or(false)
    }

    fn is_fully_addressable(&self) -> bool {
        self.mesh.local_devices().len() == self.mesh.size()
    }
}
