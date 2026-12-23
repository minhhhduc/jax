//! Port of `jax/experimental/serialize_executable.py` (checksummed executable envelope).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Upstream `_SERIALIZATION_VERSION`.
pub const SERIALIZATION_VERSION: u32 = 3;

pub fn validate_serializable_state(
    has_unloaded_executable: bool,
    has_mutable_ref: bool,
) -> Result<(), CoreIrError> {
    if !has_unloaded_executable {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Compilation does not support serialization",
        )));
    }
    if has_mutable_ref {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "can't serialize with a closed-over mutable array ref",
        )));
    }
    Ok(())
}

/// Validates the serialized executable version matching `deserialize_and_load`.
pub fn validate_serialization_version(version: u32) -> Result<(), CoreIrError> {
    if version != SERIALIZATION_VERSION {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Unexpected serialized version {version}."),
        )));
    }
    Ok(())
}

/// Validates that execution devices belong to the expected backend client.
pub fn validate_execution_devices_backend(
    backend_platform: &str,
    backend_version: &str,
    device_platform: &str,
    device_version: &str,
) -> Result<(), CoreIrError> {
    if (backend_platform, backend_version) != (device_platform, device_version) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Execution devices belong to a client other than `backend`. Got backend client: ({backend_platform:?}, {backend_version:?}) and execution devices client: ({device_platform:?}, {device_version:?})"
            ),
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerializedExecutable {
    pub bytes: Vec<u8>,
}

impl SerializedExecutable {
    pub fn wrap(payload: &[u8]) -> Self {
        let mut h = DefaultHasher::new();
        payload.hash(&mut h);
        let checksum = h.finish();
        let mut bytes = Vec::with_capacity(8 + payload.len());
        bytes.extend_from_slice(&checksum.to_le_bytes());
        bytes.extend_from_slice(payload);
        Self { bytes }
    }

    pub fn unwrap_verified(&self) -> Result<&[u8], &'static str> {
        if self.bytes.len() < 8 {
            return Err("serialized executable envelope too short");
        }
        let expected = u64::from_le_bytes(self.bytes[0..8].try_into().unwrap());
        let payload = &self.bytes[8..];
        let mut h = DefaultHasher::new();
        payload.hash(&mut h);
        if h.finish() != expected {
            return Err("serialized executable checksum mismatch");
        }
        Ok(payload)
    }
}
