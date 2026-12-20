//! Sharding abstractions built on [`Mesh`] and [`PartitionSpec`]
//! (upstream `jax/_src/sharding.py` and `sharding_impls.py`).

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::mesh::{AxisType, Mesh, MeshDevice};
use crate::_src::partition_spec::{Partition, PartitionSpec};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn validate_named_sharding_spec<D>(mesh: &Mesh<D>, spec: &PartitionSpec) -> Result<(), CoreIrError> {
    let mut seen = BTreeSet::new();
    let mut duplicate = BTreeSet::new();
    for partition in spec.partitions() {
        for axis in entry_axes(partition) {
            if !seen.insert(axis) {
                duplicate.insert(axis.to_owned());
            }
        }
    }
    if !duplicate.is_empty() {
        let axes = duplicate
            .iter()
            .map(|axis| format!("`{axis}`"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::Exception,
            format!(
                "A single NamedSharding spec specification can map every mesh axis to at most one positional dimension, but {} has duplicate entries for {axes}",
                spec.repr()
            ),
        )));
    }

    for partition in spec.partitions() {
        for axis in entry_axes(partition) {
            if !mesh.axis_names().iter().any(|name| name == axis) {
                return Err(value_error(format!(
                    "Resource axis: {axis} of {} is not found in mesh: {:?}.",
                    spec.repr(),
                    mesh.axis_names()
                )));
            }
        }
    }
    if spec
        .partitions()
        .iter()
        .any(|partition| matches!(partition, Partition::Unconstrained))
        && !mesh.axis_types().contains(&AxisType::Auto)
    {
        return Err(value_error(format!(
            "{} cannot contain `P.UNCONSTRAINED` when no mesh axis_types are `Auto`. Got mesh axis_types: {:?}",
            spec.repr(),
            mesh.axis_types()
        )));
    }

    for (kind, axes) in [("Unreduced", spec.unreduced()), ("Reduced", spec.reduced())] {
        for axis in axes {
            let Some(index) = mesh.axis_names().iter().position(|name| name == axis) else {
                return Err(value_error(format!(
                    "{kind} axes {axis} is not found in mesh axis_names={:?}. Got spec={}",
                    mesh.axis_names(),
                    spec.repr()
                )));
            };
            if matches!(mesh.axis_types()[index], AxisType::Auto | AxisType::Manual) {
                return Err(value_error(format!(
                    "{kind} axes can only refer to mesh axes that is of type `Explicit`. Got {kind} axes: {:?} and mesh axis_types: {:?}",
                    axes,
                    mesh.axis_types()
                )));
            }
        }
    }
    Ok(())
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
        validate_named_sharding_spec(&mesh, &spec)?;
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

    /// Source `NamedSharding.check_compatible_aval`.
    pub fn check_compatible_aval(&self, aval_shape: &[usize]) -> Result<(), CoreIrError> {
        if aval_shape.len() < self.spec.len() {
            let extra = if aval_shape.is_empty() {
                " For scalars the PartitionSpec should be P()"
            } else {
                ""
            };
            return Err(value_error(format!(
                "Sharding NamedSharding is only valid for values of rank at least {}, but was applied to a value of rank {}.{extra}",
                self.spec.len(),
                aval_shape.len()
            )));
        }
        Ok(())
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
        self.check_compatible_aval(global_shape)?;
        if self.is_fully_replicated() || self.mesh.meta().are_all_axes_manual() {
            return Ok(out);
        }
        for (dim_idx, entry) in self.spec.partitions().iter().enumerate() {
            let mut factor = 1usize;
            for axis in entry_axes(entry) {
                let axis_index = self
                    .mesh
                    .axis_names()
                    .iter()
                    .position(|name| name == axis)
                    .expect("NamedSharding validates mesh axes at construction");
                if self.mesh.axis_types()[axis_index] == AxisType::Manual {
                    continue;
                }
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
        if self.mesh.size() == 1 {
            return true;
        }
        if !self.spec.unreduced().is_empty() {
            return false;
        }
        self.spec.partitions().iter().all(|entry| {
            entry_axes(entry)
                .iter()
                .all(|axis| self.axis_size(axis).unwrap_or(0) == 1)
        })
    }

    fn is_fully_addressable(&self) -> bool {
        self.mesh.local_devices().len() == self.mesh.size()
    }
}
