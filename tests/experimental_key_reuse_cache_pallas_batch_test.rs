use jax::experimental::key_reuse::{
    assert_consumed, assert_unconsumed, consume, KeyMask, KeyReuseTracker,
};

#[test]
fn key_reuse_primitive_contracts_validate_and_preserve_key_ids() {
    let mut tracker = KeyReuseTracker::new();
    assert_unconsumed(&tracker, 7, "contract").unwrap();
    assert_eq!(consume(&mut tracker, 7).unwrap(), 7);
    assert!(assert_unconsumed(&tracker, 7, "contract").is_err());
    assert_consumed(&tracker, 7, true, "contract").unwrap();
    assert!(assert_consumed(&tracker, 7, false, "contract").is_err());
    assert_eq!(KeyMask::from(vec![true, true]), KeyMask::All);
    assert_eq!(KeyMask::from(vec![false, false]), KeyMask::None);
}

#[test]
fn experimental_facades_keep_cache_and_pallas_contracts() {
    jax::experimental::compilation_cache::set_cache_dir("target/experimental-cache-batch");
    assert_eq!(
        jax::experimental::compilation_cache::cache_dir(),
        Some(std::path::PathBuf::from("target/experimental-cache-batch"))
    );
    assert!(jax::experimental::pallas::has_experimental_pallas_deprecated_export("reciprocal"));
    assert!(jax::experimental::pallas::has_experimental_pallas_deprecated_export("core_map"));
    assert!(!jax::experimental::pallas::has_experimental_pallas_deprecated_export("missing"));
}
