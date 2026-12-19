//! Port of core cases from `jax/tests/ffi_test.py`.
use jax::ffi::{lookup_ffi_target, register_ffi_target, FfiCallOptions};

#[test]
fn ffi_target_registration() {
    let opts = FfiCallOptions::new("rust_jax_test_op");
    assert!(!opts.has_side_effect);
    register_ffi_target("rust_jax_test_op", "cpu");
    assert_eq!(lookup_ffi_target("rust_jax_test_op").as_deref(), Some("cpu"));
    assert!(lookup_ffi_target("missing_op_xyz").is_none());
}
