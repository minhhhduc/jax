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
    pub fn encode_header(&self) -> Result<Vec<u8>, &'static str> {
        let dtype_len: u32 = self
            .dtype
            .len()
            .try_into()
            .map_err(|_| "serialization dtype is too large")?;
        let rank: u32 = self
            .shape
            .len()
            .try_into()
            .map_err(|_| "serialization rank is too large")?;
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        let dt_bytes = self.dtype.as_bytes();
        buf.extend_from_slice(&dtype_len.to_le_bytes());
        buf.extend_from_slice(dt_bytes);
        buf.extend_from_slice(&rank.to_le_bytes());
        for &d in &self.shape {
            let dimension: u64 = d
                .try_into()
                .map_err(|_| "serialization dimension is too large")?;
            buf.extend_from_slice(&dimension.to_le_bytes());
        }
        Ok(buf)
    }

    /// Decodes a header produced by [`Self::encode_header`].
    pub fn decode_header(bytes: &[u8], path: impl Into<String>) -> Result<Self, &'static str> {
        if bytes.len() < 8 || &bytes[0..4] != MAGIC {
            return Err("invalid serialization header magic");
        }
        let dt_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let mut pos: usize = 8;
        let dtype_end = pos
            .checked_add(dt_len)
            .ok_or("serialization header dtype length overflows")?;
        let rank_end = dtype_end
            .checked_add(4)
            .ok_or("serialization header rank offset overflows")?;
        if bytes.len() < rank_end {
            return Err("truncated serialization header dtype");
        }
        let dtype = std::str::from_utf8(&bytes[pos..dtype_end])
            .map_err(|_| "invalid UTF-8 dtype")?
            .to_owned();
        pos = rank_end;
        let rank = u32::from_le_bytes(bytes[dtype_end..rank_end].try_into().unwrap()) as usize;
        let shape_bytes = rank
            .checked_mul(8)
            .ok_or("serialization header shape length overflows")?;
        let shape_end = pos
            .checked_add(shape_bytes)
            .ok_or("serialization header shape offset overflows")?;
        if bytes.len() < shape_end {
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

pub mod rusttree_serialization;
pub mod rusttree_serialization_utils;
pub mod serialization;
pub mod tensorstore_impl;
