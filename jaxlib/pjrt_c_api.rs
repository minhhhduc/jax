//! The platform-neutral prefix of the pinned OpenXLA PJRT C API.
//!
//! The C table is append-only. This module owns only the fields through
//! `pjrt_api_version`; later function pointers are intentionally not modeled.
//! A caller may validate a byte prefix safely, or validate a real foreign
//! pointer through the explicitly unsafe adapter below. No Rust reference to a
//! foreign vtable is retained.

use core::fmt;
use core::mem::{align_of, offset_of, size_of};
use core::ptr;

/// PJRT ABI major version from the pinned XLA header.
pub const PJRT_API_MAJOR: i32 = 0;
/// PJRT ABI minor version from the pinned XLA header.
pub const PJRT_API_MINOR: i32 = 118;

/// Opaque extension node. Its fields are not read by this prefix adapter.
#[allow(non_camel_case_types)]
pub type PJRT_Extension_Base = core::ffi::c_void;

/// The version record embedded in [`PJRT_Api`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PJRT_Api_Version {
    /// Bytes occupied by the version record known to the producer.
    pub struct_size: usize,
    /// Optional extension chain; opaque until an extension is explicitly mapped.
    pub extension_start: *mut PJRT_Extension_Base,
    /// ABI major version supplied by the producer.
    pub major_version: i32,
    /// ABI minor version supplied by the producer.
    pub minor_version: i32,
}

/// The known PJRT API-table prefix.
///
/// The upstream C declaration continues with function pointers after
/// `pjrt_api_version`. This Rust type intentionally stops at that field, so
/// constructing it cannot imply that any operation pointer is available.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PJRT_Api {
    /// Bytes occupied by the producer's complete API prefix.
    pub struct_size: usize,
    /// Optional extension chain; opaque until an extension is explicitly mapped.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Version information for this table.
    pub pjrt_api_version: PJRT_Api_Version,
}

/// The exact `PJRT_STRUCT_SIZE(PJRT_Api_Version, minor_version)` value.
pub const PJRT_API_VERSION_STRUCT_SIZE: usize =
    offset_of!(PJRT_Api_Version, minor_version) + size_of::<i32>();
/// The exact known `PJRT_STRUCT_SIZE(PJRT_Api, pjrt_api_version)` value.
pub const PJRT_API_PREFIX_SIZE: usize =
    offset_of!(PJRT_Api, pjrt_api_version) + size_of::<PJRT_Api_Version>();

/// A durable copy of the validated fields needed by the prefix adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ValidatedApiPrefix {
    /// Producer-reported size of the complete API table.
    pub reported_size: usize,
    /// Validated ABI major version.
    pub major_version: i32,
    /// Producer ABI minor version. Newer values are usable only through this
    /// known prefix; no unknown field is read by this crate.
    pub minor_version: i32,
}

/// Prefix-validation failures. Values are owned so they remain valid after a
/// foreign API table or its plugin is unloaded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtAbiError {
    /// A null API pointer was supplied.
    NullApiPointer,
    /// A raw pointer is not aligned for the C table.
    MisalignedApiPointer { address: usize, alignment: usize },
    /// A byte slice does not contain the first `struct_size` word.
    TruncatedStructSize { available: usize, required: usize },
    /// The reported table is too short for the version field that this adapter
    /// needs to read.
    StructSizeTooSmall { reported: usize, required: usize },
    /// The embedded version record is too short for its major/minor fields.
    VersionStructSizeTooSmall { reported: usize, required: usize },
    /// A byte slice does not contain the known prefix, even though the foreign
    /// table reports that it does.
    TruncatedKnownPrefix { available: usize, required: usize },
    /// The producer supplied a negative ABI component.
    NegativeVersion { major: i32, minor: i32 },
    /// The ABI major is incompatible with this adapter.
    MajorVersionMismatch { expected: i32, actual: i32 },
}

impl fmt::Display for PjrtAbiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullApiPointer => f.write_str("PJRT API pointer is null"),
            Self::MisalignedApiPointer { address, alignment } => write!(
                f,
                "PJRT API pointer 0x{address:x} is not aligned to {alignment} bytes"
            ),
            Self::TruncatedStructSize {
                available,
                required,
            } => write!(
                f,
                "PJRT API byte prefix has {available} bytes; {required} are required for struct_size"
            ),
            Self::StructSizeTooSmall { reported, required } => write!(
                f,
                "PJRT API struct_size {reported} is smaller than required prefix {required}"
            ),
            Self::VersionStructSizeTooSmall { reported, required } => write!(
                f,
                "PJRT API version struct_size {reported} is smaller than required prefix {required}"
            ),
            Self::TruncatedKnownPrefix {
                available,
                required,
            } => write!(
                f,
                "PJRT API byte prefix has {available} bytes; {required} are required for the known prefix"
            ),
            Self::NegativeVersion { major, minor } => {
                write!(
                    f,
                    "PJRT API version components must be nonnegative (major={major}, minor={minor})"
                )
            }
            Self::MajorVersionMismatch { expected, actual } => write!(
                f,
                "PJRT API major version {actual} is incompatible; expected {expected}"
            ),
        }
    }
}

impl std::error::Error for PjrtAbiError {}

fn validate_version(
    reported_size: usize,
    major_version: i32,
    minor_version: i32,
) -> Result<ValidatedApiPrefix, PjrtAbiError> {
    if major_version < 0 || minor_version < 0 {
        return Err(PjrtAbiError::NegativeVersion {
            major: major_version,
            minor: minor_version,
        });
    }
    if major_version != PJRT_API_MAJOR {
        return Err(PjrtAbiError::MajorVersionMismatch {
            expected: PJRT_API_MAJOR,
            actual: major_version,
        });
    }
    Ok(ValidatedApiPrefix {
        reported_size,
        major_version,
        minor_version,
    })
}

fn validate_reported_size(reported_size: usize) -> Result<(), PjrtAbiError> {
    if reported_size < PJRT_API_PREFIX_SIZE {
        Err(PjrtAbiError::StructSizeTooSmall {
            reported: reported_size,
            required: PJRT_API_PREFIX_SIZE,
        })
    } else {
        Ok(())
    }
}

fn validate_version_struct_size(reported_size: usize) -> Result<(), PjrtAbiError> {
    if reported_size < PJRT_API_VERSION_STRUCT_SIZE {
        Err(PjrtAbiError::VersionStructSizeTooSmall {
            reported: reported_size,
            required: PJRT_API_VERSION_STRUCT_SIZE,
        })
    } else {
        Ok(())
    }
}

/// Validate a copied byte prefix without dereferencing foreign memory.
///
/// The bytes must use the host C ABI's native endianness. A larger reported
/// size is accepted: only the known prefix is inspected, and unknown extension
/// fields are not interpreted.
pub fn validate_api_prefix_bytes(bytes: &[u8]) -> Result<ValidatedApiPrefix, PjrtAbiError> {
    let size_bytes = size_of::<usize>();
    if bytes.len() < size_bytes {
        return Err(PjrtAbiError::TruncatedStructSize {
            available: bytes.len(),
            required: size_bytes,
        });
    }
    let mut size_array = [0_u8; size_of::<usize>()];
    size_array.copy_from_slice(&bytes[..size_bytes]);
    let reported_size = usize::from_ne_bytes(size_array);
    validate_reported_size(reported_size)?;
    if bytes.len() < PJRT_API_PREFIX_SIZE {
        return Err(PjrtAbiError::TruncatedKnownPrefix {
            available: bytes.len(),
            required: PJRT_API_PREFIX_SIZE,
        });
    }

    let version_offset = offset_of!(PJRT_Api, pjrt_api_version);
    let mut version_size_bytes = [0_u8; size_of::<usize>()];
    version_size_bytes.copy_from_slice(&bytes[version_offset..version_offset + size_of::<usize>()]);
    let version_struct_size = usize::from_ne_bytes(version_size_bytes);
    validate_version_struct_size(version_struct_size)?;

    let major_offset = version_offset + offset_of!(PJRT_Api_Version, major_version);
    let minor_offset = version_offset + offset_of!(PJRT_Api_Version, minor_version);
    let mut major_bytes = [0_u8; size_of::<i32>()];
    let mut minor_bytes = [0_u8; size_of::<i32>()];
    major_bytes.copy_from_slice(&bytes[major_offset..major_offset + size_of::<i32>()]);
    minor_bytes.copy_from_slice(&bytes[minor_offset..minor_offset + size_of::<i32>()]);
    validate_version(
        reported_size,
        i32::from_ne_bytes(major_bytes),
        i32::from_ne_bytes(minor_bytes),
    )
}

/// Validate the known prefix of a foreign PJRT API table.
///
/// # Safety
///
/// The caller must guarantee that `api` is readable and remains alive for the
/// duration of this call, is aligned to `align_of::<PJRT_Api>()`, and points to
/// memory laid out by the pinned C declaration. At least the outer
/// `struct_size`, the nested version `struct_size`, and the major/minor fields
/// must be initialized and physically readable before they are read. The
/// outer and nested reported sizes must cover those fields. The extension
/// pointers and padding are not read or required to be initialized. This
/// function copies only those scalar fields and retains no pointer or
/// reference into the foreign table.
pub unsafe fn validate_api_ptr(api: *const PJRT_Api) -> Result<ValidatedApiPrefix, PjrtAbiError> {
    if api.is_null() {
        return Err(PjrtAbiError::NullApiPointer);
    }
    let address = api as usize;
    let alignment = align_of::<PJRT_Api>();
    if !address.is_multiple_of(alignment) {
        return Err(PjrtAbiError::MisalignedApiPointer { address, alignment });
    }

    // SAFETY: The caller's contract guarantees the first word is readable and
    // aligned; no field beyond that word is touched until its size is checked.
    let reported_size = unsafe { ptr::read(ptr::addr_of!((*api).struct_size)) };
    validate_reported_size(reported_size)?;
    // SAFETY: The outer size check covers the embedded size word. Reading this
    // scalar is required before any other version field may be inspected.
    let version_struct_size =
        unsafe { ptr::read(ptr::addr_of!((*api).pjrt_api_version.struct_size)) };
    validate_version_struct_size(version_struct_size)?;
    // SAFETY: The nested size check covers each scalar field read below, and
    // the caller guarantees those fields are initialized and readable.
    let major_version = unsafe { ptr::read(ptr::addr_of!((*api).pjrt_api_version.major_version)) };
    // SAFETY: See the major-version read above.
    let minor_version = unsafe { ptr::read(ptr::addr_of!((*api).pjrt_api_version.minor_version)) };
    validate_version(reported_size, major_version, minor_version)
}
