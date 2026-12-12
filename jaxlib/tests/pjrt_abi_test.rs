use std::mem::MaybeUninit;
use std::mem::{align_of, offset_of, size_of};

use jaxlib::pjrt_c_api::{
    PJRT_API_MAJOR, PJRT_API_MINOR, PJRT_API_PREFIX_SIZE, PJRT_API_VERSION_STRUCT_SIZE, PJRT_Api,
    PJRT_Api_Version, PjrtAbiError, validate_api_prefix_bytes, validate_api_ptr,
};

fn prefix_bytes(reported_size: usize, major: i32, minor: i32) -> Vec<u8> {
    let mut bytes = vec![0_u8; PJRT_API_PREFIX_SIZE];
    bytes[..size_of::<usize>()].copy_from_slice(&reported_size.to_ne_bytes());
    let version_offset = offset_of!(PJRT_Api, pjrt_api_version);
    bytes[version_offset..version_offset + size_of::<usize>()]
        .copy_from_slice(&PJRT_API_VERSION_STRUCT_SIZE.to_ne_bytes());
    let major_offset =
        offset_of!(PJRT_Api, pjrt_api_version) + offset_of!(PJRT_Api_Version, major_version);
    let minor_offset =
        offset_of!(PJRT_Api, pjrt_api_version) + offset_of!(PJRT_Api_Version, minor_version);
    bytes[major_offset..major_offset + size_of::<i32>()].copy_from_slice(&major.to_ne_bytes());
    bytes[minor_offset..minor_offset + size_of::<i32>()].copy_from_slice(&minor.to_ne_bytes());
    bytes
}

#[test]
fn rust_prefix_matches_pinned_c_layout() {
    assert_eq!(PJRT_API_VERSION_STRUCT_SIZE, size_of::<PJRT_Api_Version>());
    assert_eq!(PJRT_API_PREFIX_SIZE, size_of::<PJRT_Api>());
    assert_eq!(
        offset_of!(PJRT_Api, pjrt_api_version),
        size_of::<usize>() * 2
    );
    assert_eq!(align_of::<PJRT_Api>(), align_of::<usize>());
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(size_of::<PJRT_Api>(), 40);
        assert_eq!(align_of::<PJRT_Api>(), 8);
        assert_eq!(offset_of!(PJRT_Api, pjrt_api_version), 16);
        assert_eq!(size_of::<PJRT_Api_Version>(), 24);
        assert_eq!(PJRT_API_VERSION_STRUCT_SIZE, 24);
    }
}

#[test]
fn truncated_byte_prefix_is_rejected_before_version_reads() {
    let error = validate_api_prefix_bytes(&[0_u8; 1]).unwrap_err();
    assert_eq!(
        error,
        PjrtAbiError::TruncatedStructSize {
            available: 1,
            required: size_of::<usize>(),
        }
    );
}

#[test]
fn reported_size_must_cover_known_prefix() {
    let bytes = prefix_bytes(PJRT_API_PREFIX_SIZE - 1, PJRT_API_MAJOR, PJRT_API_MINOR);
    let error = validate_api_prefix_bytes(&bytes).unwrap_err();
    assert_eq!(
        error,
        PjrtAbiError::StructSizeTooSmall {
            reported: PJRT_API_PREFIX_SIZE - 1,
            required: PJRT_API_PREFIX_SIZE,
        }
    );
}

#[test]
fn embedded_version_size_must_cover_version_fields() {
    let mut bytes = prefix_bytes(PJRT_API_PREFIX_SIZE, PJRT_API_MAJOR, PJRT_API_MINOR);
    let version_offset = offset_of!(PJRT_Api, pjrt_api_version);
    bytes[version_offset..version_offset + size_of::<usize>()]
        .copy_from_slice(&(PJRT_API_VERSION_STRUCT_SIZE - 1).to_ne_bytes());
    let error = validate_api_prefix_bytes(&bytes).unwrap_err();
    assert_eq!(
        error,
        PjrtAbiError::VersionStructSizeTooSmall {
            reported: PJRT_API_VERSION_STRUCT_SIZE - 1,
            required: PJRT_API_VERSION_STRUCT_SIZE,
        }
    );
}

#[test]
fn newer_minor_is_accepted_without_reading_unknown_extensions() {
    let bytes = prefix_bytes(
        PJRT_API_PREFIX_SIZE + 4096,
        PJRT_API_MAJOR,
        PJRT_API_MINOR + 1,
    );
    let validated = validate_api_prefix_bytes(&bytes).expect("known prefix should remain usable");
    assert_eq!(validated.minor_version, PJRT_API_MINOR + 1);
    assert_eq!(validated.reported_size, PJRT_API_PREFIX_SIZE + 4096);
}

#[test]
fn negative_version_is_rejected() {
    let bytes = prefix_bytes(PJRT_API_PREFIX_SIZE, PJRT_API_MAJOR, -1);
    assert!(matches!(
        validate_api_prefix_bytes(&bytes),
        Err(PjrtAbiError::NegativeVersion {
            major: PJRT_API_MAJOR,
            minor: -1,
        })
    ));
}

#[test]
fn incompatible_major_is_rejected() {
    let bytes = prefix_bytes(PJRT_API_PREFIX_SIZE, PJRT_API_MAJOR + 1, PJRT_API_MINOR);
    assert!(matches!(
        validate_api_prefix_bytes(&bytes),
        Err(PjrtAbiError::MajorVersionMismatch {
            expected: PJRT_API_MAJOR,
            actual: 1,
        })
    ));
}

#[test]
fn raw_pointer_adapter_reads_only_declared_known_prefix() {
    let api = PJRT_Api {
        struct_size: PJRT_API_PREFIX_SIZE,
        extension_start: std::ptr::null_mut(),
        pjrt_api_version: PJRT_Api_Version {
            struct_size: PJRT_API_VERSION_STRUCT_SIZE,
            extension_start: std::ptr::null_mut(),
            major_version: PJRT_API_MAJOR,
            minor_version: PJRT_API_MINOR,
        },
    };
    // SAFETY: `api` is a fully initialized repr(C) value with the pinned
    // prefix layout and lives until validation returns.
    let validated = unsafe { validate_api_ptr(&api) }.expect("valid prefix");
    assert_eq!(validated.major_version, PJRT_API_MAJOR);
}

#[test]
fn raw_pointer_adapter_rejects_short_embedded_version() {
    let api = PJRT_Api {
        struct_size: PJRT_API_PREFIX_SIZE,
        extension_start: std::ptr::null_mut(),
        pjrt_api_version: PJRT_Api_Version {
            struct_size: PJRT_API_VERSION_STRUCT_SIZE - 1,
            extension_start: std::ptr::null_mut(),
            major_version: PJRT_API_MAJOR,
            minor_version: PJRT_API_MINOR,
        },
    };
    // SAFETY: `api` is initialized and readable; the adapter must reject the
    // nested size before reading major/minor.
    let error = unsafe { validate_api_ptr(&api) }.unwrap_err();
    assert_eq!(
        error,
        PjrtAbiError::VersionStructSizeTooSmall {
            reported: PJRT_API_VERSION_STRUCT_SIZE - 1,
            required: PJRT_API_VERSION_STRUCT_SIZE,
        }
    );
}

#[test]
fn raw_pointer_adapter_reads_only_initialized_scalar_fields() {
    let mut storage = MaybeUninit::<PJRT_Api>::uninit();
    let pointer = storage.as_mut_ptr();
    // SAFETY: The adapter's contract requires only these four scalar fields.
    // The extension pointers and padding remain uninitialized and are never
    // read. The storage remains alive for the validation call.
    unsafe {
        std::ptr::addr_of_mut!((*pointer).struct_size).write(PJRT_API_PREFIX_SIZE);
        std::ptr::addr_of_mut!((*pointer).pjrt_api_version.struct_size)
            .write(PJRT_API_VERSION_STRUCT_SIZE);
        std::ptr::addr_of_mut!((*pointer).pjrt_api_version.major_version).write(PJRT_API_MAJOR);
        std::ptr::addr_of_mut!((*pointer).pjrt_api_version.minor_version).write(PJRT_API_MINOR);
    }
    // SAFETY: The four required scalar fields above are initialized and the
    // pointer is aligned/live; the validator does not read other fields.
    let validated = unsafe { validate_api_ptr(pointer) }.expect("valid scalar prefix");
    assert_eq!(validated.minor_version, PJRT_API_MINOR);
}
