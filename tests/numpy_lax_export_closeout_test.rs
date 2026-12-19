use jax::_src::export::_export::{
    ExportOptions, MAXIMUM_SUPPORTED_SERIALIZATION_VERSION,
    MINIMUM_SUPPORTED_SERIALIZATION_VERSION,
};
use jax::_src::export::serialization_generated::EXPORTED_FLATBUFFER_FILE_IDENTIFIER;
use jax::_src::export::shape_poly_decision::ShapeDecision;
use jax::_src::numpy::array_methods::ARRAY_METHOD_NAMES;
use jax::_src::numpy::util::{canonicalize_axis, shape_size};

#[test]
fn numpy_lax_export_closeout_behave_as_expected() {
    assert!(ARRAY_METHOD_NAMES.contains(&"reshape"));
    assert_eq!(canonicalize_axis(-1, 3).unwrap(), 2);
    assert!(canonicalize_axis(3, 3).is_err());
    assert_eq!(shape_size(&[2, 3, 4]), 24);

    assert!(MINIMUM_SUPPORTED_SERIALIZATION_VERSION <= MAXIMUM_SUPPORTED_SERIALIZATION_VERSION);
    assert!(!ExportOptions::default().has_side_effects);
    assert_eq!(EXPORTED_FLATBUFFER_FILE_IDENTIFIER, "JXEX");
    assert_eq!(ShapeDecision::from_option_bool(Some(true)), ShapeDecision::True);
    assert_eq!(ShapeDecision::from_option_bool(None), ShapeDecision::Unknown);
}
