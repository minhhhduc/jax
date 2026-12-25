//! Port of `jax/_src/export/serialization.py` (versioned export envelope).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Compatibility fallback used when an older export omitted its platform.
pub fn get_platform_from_device_kind(device_kind: &str) -> Result<&'static str, CoreIrError> {
    let lowered = device_kind.to_ascii_lowercase();
    if lowered.contains("cpu") {
        Ok("cpu")
    } else if lowered.contains("tpu") {
        Ok("tpu")
    } else if ["nvidia", "tesla", "amd"]
        .iter()
        .any(|name| lowered.contains(name))
    {
        Ok("gpu")
    } else {
        Err(value_error(format!(
            "Got unexpected device_kind='{device_kind}'"
        )))
    }
}

/// Matches `_serialize_exported`'s recursive VJP precondition.
pub fn validate_vjp_order(vjp_order: usize, has_vjp: bool) -> Result<(), CoreIrError> {
    if vjp_order > 0 && !has_vjp {
        return Err(value_error(
            "serialization of an Exported that does not have vjps of high-enough order",
        ));
    }
    Ok(())
}

/// Magic header identifying a `rust-jax` exported computation envelope.
pub const EXPORT_MAGIC: &[u8; 4] = b"JXER";

/// Supported serialization format version range matching upstream `jax.export`.
pub const MIN_SUPPORTED_CALLING_CONVENTION_VERSION: u32 = 9;
pub const MAX_SUPPORTED_CALLING_CONVENTION_VERSION: u32 = 10;

/// Exact upstream flatbuffers schema version (`_SERIALIZATION_VERSION`).
pub const SERIALIZATION_VERSION: u32 = 13;

/// Exact upstream `_expired_error_msg` helper for out-of-window exports.
pub fn expired_error_msg(serialization_version: u32, jax_version: Option<&str>) -> String {
    let mut msg = format!(
        "Exported being deserialized seems to be older than the 6-month \
backward-compatibility window and cannot be deserialized anymore.\
The Exported uses serialization version {serialization_version}."
    );
    if let Some(jv) = jax_version {
        msg.push_str(&format!(" It was created with JAX version {jv}."));
    }
    msg.push_str(" See https://docs.jax.dev/en/latest/501/export.html#compatibility-guarantees.");
    msg
}

/// Minimal versioned serialized export envelope (no Python/pickle dependency).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportedEnvelope {
    pub version: u32,
    pub function_name: String,
    pub mlir_module: Vec<u8>,
}

impl ExportedEnvelope {
    /// Encode this envelope into a deterministic binary byte vector.
    pub fn serialize(&self) -> Result<Vec<u8>, CoreIrError> {
        if self.version < MIN_SUPPORTED_CALLING_CONVENTION_VERSION
            || self.version > MAX_SUPPORTED_CALLING_CONVENTION_VERSION
        {
            return Err(value_error(format!(
                "unsupported export calling convention version {}; expected [{MIN_SUPPORTED_CALLING_CONVENTION_VERSION}..={MAX_SUPPORTED_CALLING_CONVENTION_VERSION}]",
                self.version
            )));
        }
        let name_bytes = self.function_name.as_bytes();
        let mut out = Vec::with_capacity(16 + name_bytes.len() + self.mlir_module.len());
        out.extend_from_slice(EXPORT_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&(self.mlir_module.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.mlir_module);
        Ok(out)
    }

    /// Decode an [`ExportedEnvelope`] from bytes produced by [`Self::serialize`]
    /// or from an upstream JAX FlatBuffers `Exported` payload.
    pub fn deserialize(bytes: &[u8]) -> Result<Self, CoreIrError> {
        if bytes.len() >= 4 && &bytes[..4] == EXPORT_MAGIC {
            return Self::deserialize_jxer(bytes);
        }
        Self::deserialize_flatbuffer(bytes)
    }

    fn deserialize_jxer(bytes: &[u8]) -> Result<Self, CoreIrError> {
        if bytes.len() < 12 || &bytes[..4] != EXPORT_MAGIC {
            return Err(value_error("invalid export envelope header"));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version < MIN_SUPPORTED_CALLING_CONVENTION_VERSION
            || version > MAX_SUPPORTED_CALLING_CONVENTION_VERSION
        {
            return Err(value_error(format!(
                "unsupported export calling convention version {version}"
            )));
        }
        let name_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let name_end = 12usize
            .checked_add(name_len)
            .ok_or_else(|| value_error("export name length overflow"))?;
        if bytes.len() < name_end + 8 {
            return Err(value_error("truncated export envelope"));
        }
        let function_name = std::str::from_utf8(&bytes[12..name_end])
            .map_err(|_| value_error("invalid UTF-8 function name in export envelope"))?
            .to_owned();
        let mlir_len =
            u64::from_le_bytes(bytes[name_end..name_end + 8].try_into().unwrap()) as usize;
        let mlir_start = name_end + 8;
        let mlir_end = mlir_start
            .checked_add(mlir_len)
            .ok_or_else(|| value_error("export module length overflow"))?;
        if bytes.len() != mlir_end {
            return Err(value_error("export envelope length mismatch"));
        }
        Ok(Self {
            version,
            function_name,
            mlir_module: bytes[mlir_start..mlir_end].to_vec(),
        })
    }

    fn deserialize_flatbuffer(bytes: &[u8]) -> Result<Self, CoreIrError> {
        let invalid = || value_error("invalid export envelope header");
        let root = fb_u32(bytes, 0).ok_or_else(invalid)? as usize;
        let vtable_rel = fb_i32(bytes, root).ok_or_else(invalid)?;
        let vtable = (root as isize)
            .checked_sub(vtable_rel as isize)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(invalid)?;
        let vtable_len = fb_u16(bytes, vtable).ok_or_else(invalid)? as usize;
        let table_len = vtable
            .checked_add(2)
            .and_then(|off| fb_u16(bytes, off))
            .ok_or_else(invalid)? as usize;
        if vtable_len < 4
            || vtable.checked_add(vtable_len).is_none_or(|end| end > bytes.len())
            || table_len < 4
            || root.checked_add(table_len).is_none_or(|end| end > bytes.len())
        {
            return Err(invalid());
        }
        let field = |idx: usize| -> Option<usize> {
            let slot = 4usize.checked_add(idx.checked_mul(2)?)?;
            if slot.checked_add(2)? > vtable_len {
                return None;
            }
            let rel = fb_u16(bytes, vtable.checked_add(slot)?)? as usize;
            (rel != 0 && rel < table_len)
                .then(|| root.checked_add(rel))
                .flatten()
        };
        let serialization_version = field(0)
            .and_then(|off| fb_u16(bytes, off))
            .ok_or_else(invalid)?;
        if serialization_version == 0 || u32::from(serialization_version) > SERIALIZATION_VERSION {
            return Err(value_error(expired_error_msg(
                u32::from(serialization_version),
                None,
            )));
        }
        let calling_convention_version = field(14)
            .and_then(|off| fb_u16(bytes, off))
            .ok_or_else(invalid)?;
        let version = u32::from(calling_convention_version);
        if version < MIN_SUPPORTED_CALLING_CONVENTION_VERSION
            || version > MAX_SUPPORTED_CALLING_CONVENTION_VERSION
        {
            return Err(value_error(format!(
                "unsupported export calling convention version {version}"
            )));
        }
        let name_bytes = field(1)
            .and_then(|off| fb_vector_slice(bytes, off))
            .ok_or_else(invalid)?;
        let function_name = std::str::from_utf8(name_bytes)
            .map_err(|_| value_error("invalid UTF-8 function name in export envelope"))?
            .to_owned();
        let mlir_module = field(13)
            .and_then(|off| fb_vector_slice(bytes, off))
            .ok_or_else(invalid)?
            .to_vec();
        Ok(Self {
            version,
            function_name,
            mlir_module,
        })
    }
}

fn fb_u16(bytes: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(off..off.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn fb_u32(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(off..off.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn fb_i32(bytes: &[u8], off: usize) -> Option<i32> {
    Some(i32::from_le_bytes(
        bytes.get(off..off.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn fb_vector_slice(bytes: &[u8], field_off: usize) -> Option<&[u8]> {
    let rel = fb_u32(bytes, field_off)? as usize;
    let vec_off = field_off.checked_add(rel)?;
    let len = fb_u32(bytes, vec_off)? as usize;
    let start = vec_off.checked_add(4)?;
    bytes.get(start..start.checked_add(len)?)
}
