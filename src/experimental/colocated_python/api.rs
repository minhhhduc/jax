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
