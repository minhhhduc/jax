use jax::experimental::jax2tf::tests::{primitives_test, shape_poly_test, sharding_test};

#[test]
fn shape_poly_contracts_validate_symbols_and_harness_options() {
    assert_eq!(shape_poly_test::TEST_NAMES.len(), 33);
    assert_eq!(shape_poly_test::parse_shape_spec("(b, _, 4)").unwrap(), vec!["b", "_", "4"]);
    assert!(shape_poly_test::parse_shape_spec("(b, )").is_err());
    let harness = shape_poly_test::check_shape_poly([Some("b, ...".into())], Some(1)).unwrap();
    assert!(harness.validate(Some(1)).is_ok());
    assert!(harness.validate(Some(2)).is_err());
    assert_eq!(shape_poly_test::eval_polymorphic_shape_contract(&[vec![None, Some(4)]]).unwrap()[0].shape, vec![None, Some(4)]);
}

#[test]
fn sharding_contracts_preserve_mesh_and_hlo_count_semantics() {
    assert_eq!(sharding_test::TEST_NAMES.len(), 9);
    assert_eq!(sharding_test::ShardingSpec::parse(Some("P")).unwrap(), sharding_test::ShardingSpec::Partitioned);
    assert_eq!(sharding_test::ShardingSpec::parse(None).unwrap(), sharding_test::ShardingSpec::Replicated);
    assert!(sharding_test::MeshContract::new("x", 2, "Auto").is_ok());
    assert!(sharding_test::MeshContract::new("x", 1, "Auto").is_err());
    let assignment = sharding_test::DeviceAssignment { computation_shape: vec![1, 1, 1, 2], num_replicas: 1 };
    assert_eq!(assignment.validate().unwrap(), 2);
    assert!(sharding_test::check_count(3, &sharding_test::CountExpectation::AtLeast(2)));
    assert!(!sharding_test::check_count(3, &sharding_test::CountExpectation::Exact(2)));
}

#[test]
fn primitive_coverage_contracts_keep_source_registries() {
    assert!(primitives_test::validate_reduce_primitive("sum"));
    assert!(primitives_test::validate_type_promotion_primitive("less_equal"));
    assert_eq!(primitives_test::REDUCE_PRIMITIVES.len(), 6);
    let harness = primitives_test::PrimitiveHarness { group_name: "eigh".into(), fullname: "eigh/foo".into(), dtype: "complex64".into(), device: "cpu".into(), associative_scan_reductions: false };
    assert_eq!(primitives_test::skip_reason(&harness), Some("Equality comparisons on eigendecompositions are not stable."));
}
