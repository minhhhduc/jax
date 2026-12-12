#[path = "../../../ci/utilities/generate_invocation_id.rs"]
mod utility;

use std::io;
pub use utility::generate_invocation_id;
use utility::{
    BcryptNtStatusError, InvocationIdError, classify_bcrypt_status,
    generate_invocation_id_with_source,
};

#[test]
fn ntstatus_zero_and_informational_values_are_success() {
    assert_eq!(classify_bcrypt_status(0), Ok(()));
    assert_eq!(classify_bcrypt_status(0x4000_0001), Ok(()));
}

#[test]
fn negative_ntstatus_preserves_signed_value_and_hex_display() {
    let error = classify_bcrypt_status(-1).unwrap_err();
    assert_eq!(error.status(), -1);
    assert_eq!(
        error.to_string(),
        "BCryptGenRandom() failed (NTSTATUS 0xFFFFFFFF)"
    );
}

#[test]
fn ntstatus_classification_does_not_change_random_bytes() {
    let bytes = [0xA5_u8; 16];
    let original = bytes;
    assert_eq!(classify_bcrypt_status(1), Ok(()));
    assert_eq!(bytes, original);
    assert!(classify_bcrypt_status(i32::MIN).is_err());
    assert_eq!(bytes, original);
}

#[test]
fn injected_bytes_are_formatted_as_lowercase_uuidv4() {
    let mut source = |bytes: &mut [u8]| {
        bytes.copy_from_slice(&[
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x06, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ]);
        Ok(())
    };
    assert_eq!(
        generate_invocation_id_with_source(&mut source).unwrap(),
        "00112233-4455-4677-8899-aabbccddeeff"
    );
}

#[test]
fn injected_bytes_preserve_all_bits_except_version_and_variant() {
    let mut source = |bytes: &mut [u8]| {
        bytes.fill(0xff);
        Ok(())
    };
    assert_eq!(
        generate_invocation_id_with_source(&mut source).unwrap(),
        "ffffffff-ffff-4fff-bfff-ffffffffffff"
    );
}

#[test]
fn random_source_failure_is_propagated() {
    let mut source = |bytes: &mut [u8]| {
        bytes.fill(0xAA);
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "test source failure",
        ))
    };
    let error = generate_invocation_id_with_source(&mut source).unwrap_err();
    assert_eq!(
        error.to_string(),
        "failed to generate invocation ID: test source failure"
    );
    assert!(matches!(error, InvocationIdError::Random(_)));
}

#[test]
fn typed_ntstatus_source_cause_is_retained_without_win32_text() {
    let mut source = |_bytes: &mut [u8]| {
        let status_error = classify_bcrypt_status(-1).unwrap_err();
        Err(io::Error::other(status_error))
    };
    let error = generate_invocation_id_with_source(&mut source).unwrap_err();
    let InvocationIdError::Random(source_error) = error;
    assert_eq!(
        source_error.to_string(),
        "BCryptGenRandom() failed (NTSTATUS 0xFFFFFFFF)"
    );
    let cause = source_error
        .get_ref()
        .and_then(|cause| cause.downcast_ref::<BcryptNtStatusError>())
        .expect("typed NTSTATUS source cause");
    assert_eq!(cause.status(), -1);
}

#[test]
fn os_source_smoke_generates_uuid() {
    let invocation_id = utility::generate_invocation_id().unwrap();
    assert_eq!(invocation_id.len(), 36);
    assert_eq!(invocation_id.as_bytes()[14], b'4');
    assert!(matches!(invocation_id.as_bytes()[19], b'8'..=b'b'));
}

#[test]
fn cli_core_writes_one_uuid_line_to_stdout() {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    assert_eq!(utility::run_with(&mut stdout, &mut stderr).unwrap(), 0);
    assert!(stderr.is_empty());
    let output = String::from_utf8(stdout).unwrap();
    assert_eq!(output.len(), 37);
    assert!(output.ends_with('\n'));
}

#[test]
fn bang_form_uses_the_same_generation_core() {
    fn generate_invocation_id() -> Result<String, InvocationIdError> {
        panic!("the macro must not resolve to a caller-local function")
    }
    let _shadowed = generate_invocation_id;

    let invocation_id = generate_invocation_id!().unwrap();
    assert_eq!(invocation_id.len(), 36);
    assert_eq!(invocation_id.as_bytes()[14], b'4');
}
