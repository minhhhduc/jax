use jax::extend::mlir::{
    self, PortableArtifactInput, dialects, ir::MlirModule, passmanager::PassManager,
};

#[test]
fn extend_mlir_exports_and_dialect_map_match_source() {
    assert!(mlir::has_mlir_export("serialize_portable_artifact"));
    assert!(dialects::has_dialect("stablehlo"));
    assert!(!dialects::has_dialect("unknown"));
    assert_eq!(dialects::DIALECTS.len(), 12);

    let module = MlirModule::parse("module {}").unwrap();
    assert_eq!(module.as_str(), "module {}");
    assert_eq!(
        PassManager::parse("builtin.module(canonicalize)")
            .unwrap()
            .pipeline,
        "builtin.module(canonicalize)"
    );
}

#[test]
fn extend_mlir_validates_frontend_inputs_and_keeps_native_opaque() {
    let module = MlirModule::parse("module {}").unwrap();
    assert!(
        mlir::serialize_portable_artifact(PortableArtifactInput::Text(""), "stablehlo", false)
            .is_err()
    );
    assert!(
        mlir::serialize_portable_artifact(PortableArtifactInput::Module(&module), "", false)
            .is_err()
    );
    assert!(matches!(
        mlir::serialize_portable_artifact(
            PortableArtifactInput::Module(&module),
            "stablehlo",
            false
        ),
        Err(jax::_src::core::CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(mlir::deserialize_portable_artifact(b"artifact").is_err());
    assert!(mlir::refine_polymorphic_shapes(&module).is_err());
    assert!(mlir::hlo_to_stablehlo("hlo").is_err());
    assert_eq!(
        mlir::lower_with_sharding_in_types("%x", true, false, false, false).unwrap(),
        "%x"
    );
    assert!(mlir::lower_with_sharding_in_types("%x", false, false, false, false).is_err());
}
