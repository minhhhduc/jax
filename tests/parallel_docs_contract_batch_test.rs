use jax::_src::core::SourceErrorClass;
use jax::_src::mesh::AxisType;
use jax::_src::parallel_examples::{
    abstract_mesh, auto_axes, explicit_axes, validate_context_mesh_match,
};

#[test]
fn abstract_mesh_contract_preserves_sizes_names_and_default_mode() {
    let mesh = abstract_mesh(&[4, 2], &["X", "Y"], None).unwrap();
    assert_eq!(mesh.axis_sizes().len(), 2);
    assert_eq!(mesh.axis_names(), &["X", "Y"]);
    assert_eq!(mesh.axis_types(), &[AxisType::Explicit, AxisType::Explicit]);
    assert_eq!(mesh.size().to_string(), "8");
    assert_eq!(mesh.meta().explicit_axes(), vec!["X", "Y"]);
}

#[test]
fn auto_axes_contract_requires_output_sharding_and_rejects_manual_axes() {
    let mesh = abstract_mesh(&[4, 2], &["X", "Y"], None).unwrap();
    assert_eq!(
        auto_axes(&mesh, Some(&["X"]), true)
            .unwrap()
            .unwrap()
            .axis_types(),
        &[AxisType::Auto, AxisType::Explicit]
    );
    assert_eq!(
        auto_axes(&mesh, None, false).unwrap_err().source_class(),
        Some(SourceErrorClass::TypeError)
    );

    let manual = abstract_mesh(&[4], &["X"], Some(&[AxisType::Manual])).unwrap();
    assert_eq!(
        auto_axes(&manual, None, true).unwrap_err().source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
}

#[test]
fn explicit_axes_contract_requires_input_sharding_and_nonempty_context() {
    let auto = abstract_mesh(&[4, 2], &["X", "Y"], Some(&[AxisType::Auto, AxisType::Explicit])).unwrap();
    let explicit = explicit_axes(&auto, Some(&["X"]), true, false).unwrap();
    assert_eq!(explicit.axis_types(), &[AxisType::Explicit, AxisType::Explicit]);
    assert_eq!(
        explicit_axes(&auto, None, false, false).unwrap_err().source_class(),
        Some(SourceErrorClass::TypeError)
    );
    assert_eq!(
        explicit_axes(&abstract_mesh(&[], &[], None).unwrap(), None, true, false)
            .unwrap_err()
            .source_class(),
        Some(SourceErrorClass::ValueError)
    );
}

#[test]
fn mesh_identity_and_partitioning_guards_preserve_boundary_errors() {
    let explicit = abstract_mesh(&[4], &["X"], None).unwrap();
    let different = abstract_mesh(&[8], &["X"], None).unwrap();
    assert!(validate_context_mesh_match(&explicit, &explicit).is_ok());
    assert_eq!(
        validate_context_mesh_match(&explicit, &different)
            .unwrap_err()
            .source_class(),
        Some(SourceErrorClass::ValueError)
    );

    let auto = abstract_mesh(&[4], &["X"], Some(&[AxisType::Auto])).unwrap();
    assert_eq!(
        explicit_axes(&auto, None, true, true).unwrap_err().source_class(),
        Some(SourceErrorClass::ValueError)
    );
    assert!(explicit_axes(&explicit, None, true, true).is_ok());
}
