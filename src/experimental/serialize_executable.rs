//! Port of `jax/experimental/serialize_executable.py` (checksummed executable envelope).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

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
