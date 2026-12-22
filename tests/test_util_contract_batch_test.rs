use std::collections::BTreeMap;

use jax::_src::test_util::{
    _dims_of_shape, _get_device_tags, BufferDonationTestCase, JaxTestCase, MeshSpec, PromotionMode,
    ScalarShape, ShapeSpec, TestUtilError, complex_plane_sample, create_mesh, dtypes,
    format_shape_dtype_string, join_tolerance, normalize_tolerance, num_float_bits,
    is_sequence, parameterized_filterable, parse_version, rand_uniform, sanitize_test_name,
    strict_promotion_if_dtypes_match, to_default_dtype, with_mesh, with_jax_dtype_defaults,
};

#[test]
fn test_util_shape_dtype_and_device_contracts_are_stable() {
    assert_eq!(sanitize_test_name("a.b (c)"), "a_b_c_");
    assert_eq!(
        format_shape_dtype_string(&ShapeSpec::Scalar(ScalarShape::Numpy), "float32"),
        "float32"
    );
    assert_eq!(
        format_shape_dtype_string(&ShapeSpec::Dims(vec![2, 3]), "float32"),
        "float32[2,3]"
    );
    assert_eq!(
        _dims_of_shape(&ShapeSpec::Scalar(ScalarShape::Python)).unwrap(),
        Vec::<usize>::new()
    );
    assert!(_get_device_tags().contains("cpu"));
    assert!(dtypes.all().contains(&"float32".to_owned()));
    assert_eq!(
        strict_promotion_if_dtypes_match(&["float32", "float32"]),
        PromotionMode::Strict
    );
    assert_eq!(
        strict_promotion_if_dtypes_match(&["float32", "int32"]),
        PromotionMode::Standard
    );
}

#[test]
fn test_util_parameter_random_and_mesh_contracts_preserve_validation() {
    assert!(rand_uniform(0, 0.0, 1.0).is_ok());
    assert!(matches!(
        rand_uniform(0, 1.0, 0.0),
        Err(TestUtilError::InvalidArgument(_))
    ));

    let cases = parameterized_filterable(
        vec![BTreeMap::from([(
            "testcase_name".to_owned(),
            "a.b".to_owned(),
        )])],
        Some("a_b"),
    )
    .unwrap();
    assert_eq!(cases[0].testcase_name, "");

    let mesh = create_mesh(&[2, 2], &["x", "y"], true, None).unwrap();
    assert_eq!(mesh.shape, [2, 2]);
    assert_eq!(
        with_mesh(&MeshSpec(vec![("x".to_owned(), 2)]))
            .unwrap()
            .shape,
        [2]
    );
}

#[test]
fn test_util_provider_boundaries_and_error_contracts_are_explicit() {
    assert_eq!(parse_version("1.2.3rc1").unwrap(), [1, 2, 3]);
    assert!(parse_version("not-a-version").is_err());
    assert_eq!(complex_plane_sample("complex64", 2, None).shape, (7, 7));
    assert!(matches!(
        jax::_src::test_util::fwd_bwd_jaxprs(()),
        Err(TestUtilError::UnsupportedProvider(_))
    ));
    let test_case = BufferDonationTestCase(JaxTestCase::new());
    assert!(test_case.assert_deleted(true).is_ok());
    assert!(test_case.assert_not_deleted(false).is_ok());
}

#[test]
fn test_util_dtype_defaults_and_tolerance_contracts_match_source() {
    assert_eq!(num_float_bits("float32").unwrap(), 32);
    assert!(num_float_bits("int32").is_err());
    assert!(is_sequence(&[1, 2, 3]));
    assert_eq!(to_default_dtype("float64"), "float32");
    assert_eq!(
        with_jax_dtype_defaults(true).options["use_defaults"],
        "true"
    );
    let first = normalize_tolerance(Some(1e-6), None);
    let second = normalize_tolerance(Some(1e-5), None);
    assert_eq!(join_tolerance(&first, &second)["float32"], 1e-5);
}
