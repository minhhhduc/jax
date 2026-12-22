use jax::_src::internal_test_util::test_harnesses::{
    _can_bitcast, _get_max_identity, _get_min_identity, define_contract, dtypes_to_str,
    parameterized, wrap_and_split, ArgDescriptor, Harness, HarnessContract, HarnessError,
    HarnessValue, Limitation, RandArg, StaticArg, HARNESS_FACTORY_NAMES,
};

#[test]
fn harness_descriptor_contract_preserves_source_filtering_and_order() {
    let harness = Harness::new(
        "lax.eq",
        "shape=(2, 3)",
        "lax.eq_p",
        vec![
            RandArg::new([2, 3], "float32").into(),
            StaticArg::new(HarnessValue::Int(1)).into(),
        ],
        "float32",
    )
    .with_limitation(Limitation::new(
        "gpu only",
        true,
        ["gpu"],
        std::iter::empty::<&str>(),
        false,
    ));

    assert_eq!(harness.fullname, "lax_eq_shape__2__3_");
    assert!(!harness.filter("gpu", false, None));
    assert!(harness.filter("cpu", false, None));
    assert_eq!(
        harness
            .args_from_dynargs(&[HarnessValue::Bool(true)])
            .unwrap()[1],
        HarnessValue::Int(1)
    );
    assert!(matches!(
        harness.args_maker(0),
        Err(HarnessError::UnsupportedProvider { .. })
    ));
}

#[test]
fn harness_dtype_and_identity_contracts_match_source_categories() {
    assert_eq!(
        dtypes_to_str(&["int8", "int16", "int32", "int64"], false),
        "signed"
    );
    assert_eq!(dtypes_to_str(&[], true), "all");
    assert!(_can_bitcast("int32", "float32"));
    assert!(!_can_bitcast("int32", "float64"));
    assert_eq!(_get_max_identity("bool"), Some(HarnessValue::Bool(false)));
    assert_eq!(
        _get_min_identity("uint8"),
        Some(HarnessValue::Unsigned(u64::MAX))
    );
}

#[test]
fn harness_parameterization_keeps_factory_names_and_native_boundary() {
    assert!(HARNESS_FACTORY_NAMES.contains(&"_make_conv_harness"));
    let cases = parameterized(
        [Harness::new(
            "conv",
            "dtype",
            "lax.conv_general_dilated",
            Vec::new(),
            "float32",
        )],
        "cpu",
        None,
        false,
    )
    .unwrap();
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].testcase_name, "conv_dtype");
    let filtered = parameterized(
        [cases[0].harness.clone()],
        "cpu",
        Some("conv_dtype"),
        false,
    )
    .unwrap();
    assert_eq!(filtered[0].testcase_name, "");
    assert!(matches!(
        wrap_and_split(),
        Err(HarnessError::UnsupportedProvider { .. })
    ));
}

#[test]
fn harness_without_group_preserves_source_testcase_name_contract() {
    let harness = Harness::new_without_group(
        "shape=(2, 3)",
        "lax.reshape",
        Vec::new(),
        "float32",
    );
    assert_eq!(harness.fullname, "shape__2__3_");
    assert_eq!(harness.to_string(), "shape__2__3_");
}

#[test]
fn harness_contract_retains_factory_metadata_and_argument_order() {
    let harness = define_contract(
        HarnessContract::new(
            "_make_reshape_harness",
            Some("reshape"),
            "shape=(2,3)",
            "lax.reshape",
            vec![
                RandArg::new([2, 3], "float32").into(),
                StaticArg::new(HarnessValue::Shape(vec![3, 2])).into(),
            ],
            "float32",
        )
        .with_rng_factory("rand_default")
        .with_param("new_sizes", "(3, 2)")
        .with_limitation(Limitation::all("provider")),
    );

    assert_eq!(harness.params["factory"], "_make_reshape_harness");
    assert_eq!(harness.params["new_sizes"], "(3, 2)");
    assert_eq!(harness.rng_factory, "rand_default");
    assert_eq!(harness.callable_name, "lax.reshape");
    assert!(matches!(
        harness.arg_descriptors[1],
        ArgDescriptor::Static(StaticArg {
            value: HarnessValue::Shape(_)
        })
    ));
    assert_eq!(harness.jax_unimplemented.len(), 1);
}

#[test]
fn parameterized_missing_filter_reports_source_case_names() {
    let error = parameterized(
        [Harness::new("lax", "reshape", "lax.reshape", Vec::new(), "float32")],
        "cpu",
        Some("missing"),
        false,
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Cannot find test case with name containing missing.Names are:lax_reshape"
    );
}
