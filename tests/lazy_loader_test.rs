//! Port of `jax/tests/lazy_loader_test.py`.

use jax::_src::lazy_loader::LazyModuleSpec;

#[test]
fn lazy_module_spec_attach_dir_and_contains() {
    let spec = LazyModuleSpec::attach("jax.experimental", ["sparse", "ode", "jet"]);
    assert_eq!(spec.package_name, "jax.experimental");
    assert_eq!(spec.dir(), &["sparse", "ode", "jet"]);
    assert!(spec.contains("sparse"));
    assert!(spec.contains("ode"));
    assert!(!spec.contains("nonexistent"));
}
