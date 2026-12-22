use jax::tools::{
    evaluate_sampler_bias::{
        has_evaluate_sampler_bias_export, parse_extra_kwargs, parse_value_string, ParsedValue,
    },
    jax_to_ir::{
        has_jax_to_ir_export, parse_ir_format, parse_shape_str, validate_input_constants,
        validate_output_destinations, IrFormat,
    },
    pgo_nsys_converter::{
        has_pgo_nsys_converter_export, parse_kernel_name, report_name, PgoConverterOptions,
    },
};

#[test]
fn sampler_bias_parser_contract_matches_source_tests() {
    assert_eq!(parse_value_string("true"), ParsedValue::Bool(true));
    assert_eq!(parse_value_string("false"), ParsedValue::Bool(false));
    assert_eq!(parse_value_string("42"), ParsedValue::Int(42));
    assert_eq!(parse_value_string("3.14"), ParsedValue::Float(3.14));
    assert_eq!(
        parse_value_string("exact"),
        ParsedValue::Text("exact".into())
    );

    let kwargs = parse_extra_kwargs(&["--method=exact", "--a", "2.0", "--flag"]);
    assert_eq!(kwargs.get("method"), Some(&ParsedValue::Text("exact".into())));
    assert_eq!(kwargs.get("a"), Some(&ParsedValue::Float(2.0)));
    assert_eq!(kwargs.get("flag"), Some(&ParsedValue::Bool(true)));
    assert!(has_evaluate_sampler_bias_export("parse_extra_kwargs"));
}

#[test]
fn jax_to_ir_shape_and_destination_contracts_match_source() {
    assert_eq!(parse_ir_format("HLO").unwrap(), IrFormat::Hlo);
    assert_eq!(parse_ir_format("TF").unwrap(), IrFormat::Tf);
    let shape = parse_shape_str("f32[1, 2,3]").unwrap();
    assert_eq!(shape.dtype, "f32");
    assert_eq!(shape.shape, vec![1, 2, 3]);
    assert_eq!(parse_shape_str("f32[]").unwrap().shape, Vec::<usize>::new());
    assert!(parse_shape_str("bad[1]").is_err());
    assert!(validate_input_constants(&["x", "y"], &["z"]).is_ok());
    assert!(validate_input_constants(&["x", "y"], &["y"]).is_err());
    assert!(validate_output_destinations(Some("out.hlo"), None).is_ok());
    assert!(validate_output_destinations(None, None).is_err());
    assert!(has_jax_to_ir_export("parse_shape_str"));
}

#[test]
fn pgo_converter_contract_selects_report_and_extracts_kernel() {
    let options = PgoConverterOptions::new("profile.sqlite");
    assert!(options.validate().is_ok());
    assert_eq!(report_name("nvtx_kern_sum,nvtxkernsum"), "nvtx_kern_sum");
    assert_eq!(report_name("nvtxkernsum"), "nvtxkernsum");
    assert_eq!(
        parse_kernel_name("hlo_op=dot_general#17"),
        Some("dot_general")
    );
    assert_eq!(parse_kernel_name("unrelated"), None);
    assert!(has_pgo_nsys_converter_export("report_name"));
}
