//! Port of core cases from `jax/tests/hijax_test.py`.
use jax::experimental::hijax::HiPrimitiveSpec;

#[test]
fn hijax_spec_fields() {
    let spec = HiPrimitiveSpec::new("custom_hi", true);
    assert_eq!(spec.name, "custom_hi");
    assert!(spec.has_effects);
}
