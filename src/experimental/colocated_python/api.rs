//! Port of `jax/experimental/colocated_python/api.py`.

use std::collections::BTreeMap;

use crate::_src::core::{SourceError, SourceErrorClass};

pub use super::ColocatedSpec;

/// Minimal device metadata needed by the colocated-CPU front-end contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: u64,
    pub kind: String,
    pub colocation_id: u64,
}

/// Shape-preserving mesh descriptor used by the frontend before native mesh
/// construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuMesh {
    pub axis_names: Vec<String>,
    pub axis_sizes: Vec<usize>,
    pub device_ids: Vec<u64>,
    pub axis_types: Vec<String>,
}

impl CpuMesh {
    pub fn new(
        axis_names: impl IntoIterator<Item = impl Into<String>>,
        axis_sizes: impl IntoIterator<Item = usize>,
        device_ids: impl IntoIterator<Item = u64>,
    ) -> Self {
        let axis_names = axis_names.into_iter().map(Into::into).collect();
        let axis_sizes = axis_sizes.into_iter().collect();
        Self {
            axis_names,
            axis_sizes,
            device_ids: device_ids.into_iter().collect(),
            axis_types: Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<(), SourceError> {
        if self.axis_names.len() != self.axis_sizes.len() {
            return Err(value_error("mesh axis names and sizes must have the same length"));
        }
        if self.axis_names.iter().any(String::is_empty) {
            return Err(value_error("mesh axis names must be non-empty"));
        }
        let mut names = std::collections::BTreeSet::new();
        if self.axis_names.iter().any(|name| !names.insert(name)) {
            return Err(value_error("mesh axis names must be unique"));
        }
        if self.axis_sizes.iter().any(|&size| size == 0) {
            return Err(value_error("mesh axis sizes must be positive"));
        }
        let expected = self.axis_sizes.iter().product::<usize>();
        if expected != self.device_ids.len() {
            return Err(value_error(format!(
                "mesh has {expected} slots but {} devices",
                self.device_ids.len()
            )));
        }
        if self.device_ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(value_error("mesh device IDs must be unique"));
        }
        Ok(())
    }
}

/// Device metadata used by the CPU-backend fallback path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessDeviceInfo {
    pub id: u64,
    pub process_index: usize,
    pub kind: String,
}

impl ProcessDeviceInfo {
    pub fn new(id: u64, process_index: usize, kind: impl Into<String>) -> Self {
        Self {
            id,
            process_index,
            kind: kind.into(),
        }
    }
}

impl DeviceInfo {
    pub fn new(id: u64, kind: impl Into<String>, colocation_id: u64) -> Self {
        Self {
            id,
            kind: kind.into(),
            colocation_id,
        }
    }

    fn label(&self) -> String {
        format!("{} device {}", self.kind, self.id)
    }
}

/// Find CPU device IDs colocated with `devices`, preserving input order.
///
/// `all_devices` is the backend inventory used by the native boundary. The
/// source implementation performs the same lookup through the active backend.
pub fn colocated_cpu_device_ids(
    devices: &[DeviceInfo],
    all_devices: &[DeviceInfo],
) -> Result<Vec<u64>, SourceError> {
    let Some(first) = devices.first() else {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "devices must be non-empty",
        ));
    };
    if first.kind == "cpu" && devices.iter().all(|device| device.kind == "cpu") {
        return Ok(devices.iter().map(|device| device.id).collect());
    }

    let mut cpu_by_colocation: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for device in all_devices.iter().filter(|device| device.kind == "cpu") {
        cpu_by_colocation
            .entry(device.colocation_id)
            .or_default()
            .push(device.id);
    }
    if cpu_by_colocation.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "No CPU devices found",
        ));
    }

    let mut colocated = Vec::with_capacity(devices.len());
    for device in devices {
        let matches = cpu_by_colocation
            .get(&device.colocation_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        match matches {
            [] => {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("Device {} has no colocated devices", device.label()),
                ));
            }
            [cpu_id] => colocated.push(*cpu_id),
            matches => {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Ambiguous colocated devices; device {} has {} colocated devices: {:?}",
                        device.label(),
                        matches.len(),
                        matches
                    ),
                ));
            }
        }
    }
    Ok(colocated)
}

pub fn colocated_cpu_devices(
    devices: &[DeviceInfo],
    all_devices: &[DeviceInfo],
) -> Result<Vec<u64>, SourceError> {
    colocated_cpu_device_ids(devices, all_devices)
}

/// Replace a mesh's devices while retaining its shape and axis metadata.
pub fn colocated_cpu_mesh(
    mesh: &CpuMesh,
    devices: &[DeviceInfo],
    all_devices: &[DeviceInfo],
) -> Result<CpuMesh, SourceError> {
    mesh.validate()?;
    if devices.len() != mesh.device_ids.len() {
        return Err(value_error(format!(
            "mesh has {} devices but received {}",
            mesh.device_ids.len(),
            devices.len()
        )));
    }
    let mut result = mesh.clone();
    result.device_ids = colocated_cpu_device_ids(devices, all_devices)?;
    result.validate()?;
    Ok(result)
}

/// Implements the source fallback that pairs devices with local CPU devices.
pub fn fallback_cpu_device_ids(
    devices: &[ProcessDeviceInfo],
    cpu_devices: &[ProcessDeviceInfo],
) -> Result<Vec<u64>, SourceError> {
    if devices.is_empty() {
        return Err(value_error("devices must be non-empty"));
    }
    let mut by_process: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
    for device in cpu_devices.iter().filter(|device| device.kind == "cpu") {
        by_process
            .entry(device.process_index)
            .or_default()
            .push(device.id);
    }
    for ids in by_process.values_mut() {
        ids.reverse();
    }
    devices
        .iter()
        .map(|device| {
            by_process
                .get_mut(&device.process_index)
                .and_then(Vec::pop)
                .ok_or_else(|| {
                    value_error(format!(
                        "Process {} does not have enough local CPU devices",
                        device.process_index
                    ))
                })
        })
        .collect()
}

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}
