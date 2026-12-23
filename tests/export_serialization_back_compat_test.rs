//! Port of `jax/tests/export_serialization_back_compat_test.py`.

use jax::experimental::serialize_executable::SerializedExecutable;

#[test]
fn serialized_executable_roundtrips_with_checksum() {
    let exec = SerializedExecutable::wrap(b"payload");
    assert_eq!(exec.unwrap_verified().unwrap(), b"payload");
}
