//! Port of `jax/tests/array_api_test.py`.

use jax::_src::numpy::array_api_metadata::{check_api_version, ARRAY_API_VERSION};

#[test]
fn array_api_version_check_accepts_current_and_rejects_unknown() {
    assert_eq!(ARRAY_API_VERSION, "2025.12");
    assert!(check_api_version(None).is_ok());
    assert!(check_api_version(Some("2025.12")).is_ok());
    assert!(check_api_version(Some("1999.01")).is_err());
}
