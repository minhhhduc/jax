use jax::_src::core::CoreIrError;
use jax::{export, image, ops};

#[test]
fn export_facade_matches_source_names_and_types() {
    assert!(export::has_export_export("DisabledSafetyCheck"));
    assert!(export::has_export_export("Exported"));
    assert!(export::has_export_export("symbolic_shape"));
    let _: Option<export::DisabledSafetyCheck> = None;
    let _: Option<export::Exported> = None;
    let _: Option<export::SymbolicScope> = None;
    assert!(matches!(
        export::native_boundary("deserialize"),
        CoreIrError::UnsupportedProvider {
            operation: "deserialize"
        }
    ));
}

#[test]
fn image_and_ops_facades_match_source_exports() {
    assert!(image::has_image_export("resize"));
    assert!(image::has_image_export("ResizeMethod"));
    assert!(ops::has_ops_export("segment_sum"));
    assert!(ops::has_ops_export("segment_max"));
    assert_eq!(
        image::ResizeMethod::from_str("bilinear").unwrap(),
        image::ResizeMethod::Linear
    );
    assert_eq!(ops::segment_sum(&[2.0, 3.0], &[0, 1], 2).unwrap(), [2.0, 3.0]);
}

#[test]
fn lib_facade_exposes_the_source_version_and_boundaries() {
    assert_eq!(jax::lib::__version__, "0.12.1");
    assert!(jax::lib::has_lib_export("__version__"));
    assert!(matches!(
        jax::lib::native_boundary("native_loader"),
        CoreIrError::UnsupportedProvider {
            operation: "native_loader"
        }
    ));
}
