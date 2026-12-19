//! Port of `jax/experimental/array_serialization/` (binary header encode/decode).

const MAGIC: &[u8; 4] = b"JXS1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerializationMetadata {
    pub path: String,
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl SerializationMetadata {
    /// Encodes `(dtype, shape)` into a compact little-endian byte header.
    pub fn encode_header(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        let dt_bytes = self.dtype.as_bytes();
        buf.extend_from_slice(&(dt_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(dt_bytes);
        buf.extend_from_slice(&(self.shape.len() as u32).to_le_bytes());
        for &d in &self.shape {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf
    }

    /// Decodes a header produced by [`Self::encode_header`].
    pub fn decode_header(bytes: &[u8], path: impl Into<String>) -> Result<Self, &'static str> {
        if bytes.len() < 8 || &bytes[0..4] != MAGIC {
            return Err("invalid serialization header magic");
        }
        let dt_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let mut pos = 8;
        if bytes.len() < pos + dt_len + 4 {
            return Err("truncated serialization header dtype");
        }
        let dtype = std::str::from_utf8(&bytes[pos..pos + dt_len])
            .map_err(|_| "invalid UTF-8 dtype")?
            .to_owned();
        pos += dt_len;
        let rank = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if bytes.len() < pos + rank * 8 {
            return Err("truncated serialization header shape");
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            let d = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
            shape.push(d);
            pos += 8;
        }
        Ok(Self {
            path: path.into(),
            shape,
            dtype,
        })
    }
}

pub mod pytree_serialization;
pub mod pytree_serialization_utils;
pub mod serialization;
pub mod tensorstore_impl;
