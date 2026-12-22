use std::collections::BTreeMap;

use jax::_src::deprecations::{self, AttributeLookupError};
use jax::_src::internal_test_util::{deprecation_module, export_back_compat_test_util as bctu};

#[test]
fn deprecation_module_preserves_constants_and_lookup_contract() {
    deprecations::clear_warnings();
    let lookup = deprecation_module::deprecation_lookup();
    assert_eq!(deprecation_module::x, 42);
    assert_eq!(deprecation_module::deprecated_y, 101);
    assert_eq!(*lookup.get("y").unwrap(), 101);
    assert_eq!(deprecations::take_warnings().len(), 1);
    assert_eq!(
        lookup.get("z"),
        Err(AttributeLookupError::Deprecated("Please do not use z".to_owned()))
    );
    assert_eq!(
        deprecation_module::__getattr__("missing"),
        Err(AttributeLookupError::Missing {
            module: deprecation_module::MODULE_NAME.to_owned(),
            name: "missing".to_owned(),
        })
    );
}

#[test]
fn export_compatibility_data_preserves_version_and_frontend_request_contract() {
    let base = bctu::CompatTestBase::default();
    let data = base.starter_data(vec![bctu::CompatArray::new([2, 2], "float32")]);
    assert_eq!(data.testdata_version, bctu::CURRENT_TESTDATA_VERSION);
    assert_eq!(data.platform, "cpu");
    assert!(base.should_run(&data).unwrap());

    let request = base.serialize(&data, &["b + 1".to_owned()], &["custom_call".to_owned()]).unwrap();
    assert_eq!(request.input_count, 1);
    assert_eq!(request.polymorphic_shapes, ["b + 1"]);
    assert_eq!(request.allow_unstable_custom_call_targets, ["custom_call"]);

    let nested = bctu::CompatDataNest::Map(BTreeMap::from([(
        "fixture".to_owned(),
        bctu::CompatDataNest::Data(data.clone()),
    )]));
    assert_eq!(base.load_testdata_nested(&nested).unwrap(), [data.clone()]);

    let mut invalid = data;
    invalid.testdata_version = 0;
    assert!(invalid.validate().unwrap_err().to_string().contains("not recognized: 0"));
}
