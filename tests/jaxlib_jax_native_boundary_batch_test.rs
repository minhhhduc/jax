use jaxlib::_jax::{hlo_sharding_util, ifrt_programs, mlir};

#[test]
fn mlir_contract_preserves_boundary_operations_and_defaults() {
    let error = mlir::mlir_module_to_xla_computation("module", false, false).unwrap_err();
    assert_eq!(
        error.operation,
        "jaxlib._jax.mlir.mlir_module_to_xla_computation"
    );
    assert_eq!(
        mlir::serialize_portable_artifact(b"module".as_slice(), "stablehlo", false)
            .unwrap_err()
            .operation,
        "jaxlib._jax.mlir.serialize_portable_artifact"
    );
}

#[test]
fn hlo_sharding_contract_validates_dimensions_before_native_boundary() {
    let sharding = hlo_sharding_util::HloSharding::tiled(vec![2, 2], vec![0, 1, 2, 3], false);
    let error = hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(sharding.clone(), &[-1])
        .unwrap_err();
    assert_eq!(error.message, "dims must be non-negative");
    let error =
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(sharding, &[0]).unwrap_err();
    assert!(
        error
            .message
            .contains("native MLIR provider is unavailable")
    );
}

#[test]
fn ifrt_program_contract_builds_opaque_descriptors() {
    let hlo = ifrt_programs::make_hlo_program("module");
    assert_eq!(hlo.kind, "hlo");
    assert_eq!(hlo.payload, b"module");

    let colocated = ifrt_programs::make_colocated_python_program(
        "f",
        b"fn",
        &[0, 1],
        &["in".to_owned()],
        &["out0".to_owned(), "out1".to_owned(), "out2".to_owned()],
    );
    assert_eq!(colocated.kind, "colocated_python");
    assert_eq!(colocated.device_count, 2);
    assert_eq!(colocated.input_aval_count, 1);
    assert_eq!(colocated.output_aval_count, 3);

    let options = ifrt_programs::make_xla_compile_options(b"options", &[0, 1], &[0]);
    assert_eq!(
        options,
        ifrt_programs::CompileOptions {
            kind: "xla".to_owned(),
            executable_device_count: 2,
            host_callback_count: 1,
        }
    );
}
