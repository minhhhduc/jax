use jax::_src::deprecations::AttributeLookupError;
use jax::_src::internal_test_util::lazy_loader_module::{self, lazy_test_submodule};

#[test]
fn lazy_loader_module_preserves_exports_and_resolution() {
    let spec = lazy_loader_module::module_spec();
    assert_eq!(spec.package_name, lazy_loader_module::MODULE_NAME);
    assert_eq!(spec.dir(), &["lazy_test_submodule"]);
    assert_eq!(lazy_loader_module::__dir__(), lazy_loader_module::__all__);
    assert!(lazy_loader_module::has_export("lazy_test_submodule"));
    assert_eq!(
        lazy_loader_module::__getattr__("lazy_test_submodule"),
        Ok("jax._src.internal_test_util.lazy_loader_module.lazy_test_submodule")
    );
}

#[test]
fn lazy_loader_module_preserves_missing_attribute_and_submodule_behavior() {
    let error = lazy_loader_module::__getattr__("missing").unwrap_err();
    assert_eq!(
        error,
        AttributeLookupError::Missing {
            module: lazy_loader_module::MODULE_NAME.to_owned(),
            name: "missing".to_owned(),
        }
    );
    assert_eq!(
        error.to_string(),
        "module 'jax._src.internal_test_util.lazy_loader_module' has no attribute 'missing'"
    );
    assert_eq!(lazy_test_submodule::a_function(), 42);
}
