use jax::tools::{
    evaluate_sampler_bias::{
        EvaluationResult, QuantileResult, evaluate_bias, format_table_output,
        get_scipy_distribution, has_evaluate_sampler_bias_export, parse_extra_kwargs,
        parse_value_string, ParsedValue,
    },
    jax_to_ir::{
        has_jax_to_ir_export, parse_ir_format, parse_shape_str, validate_input_constants,
        validate_output_destinations, IrFormat,
    },
    pgo_nsys_converter::{
        format_cost_lines, has_pgo_nsys_converter_export, parse_kernel_name, report_name,
        PgoConverterOptions,
    },
};
use indexmap::IndexMap;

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
fn jax_to_ir_shape_parser_covers_source_dtype_and_error_contracts() {
    for dtype in [
        "pred", "u1", "u2", "u4", "u8", "u16", "u32", "u64", "s1", "s2", "s4",
        "s8", "s16", "s32", "s64", "bf16", "f16", "f32", "f64", "c64", "c128",
    ] {
        let parsed = parse_shape_str(&format!("{dtype}[ 1, 2 ]")).unwrap();
        assert_eq!(parsed.dtype, dtype);
        assert_eq!(parsed.shape.as_slice(), &[1, 2]);
    }

    assert_eq!(parse_shape_str("f32[0]").unwrap().shape.as_slice(), &[0]);
    assert_eq!(parse_shape_str("f32[ ]").unwrap().shape, Vec::<usize>::new());
    for invalid in ["foo[]", "f32", "f32[1,]", "f32[-1]", "f32[1.0]"] {
        let error = parse_shape_str(invalid).unwrap_err();
        assert!(error.to_string().contains(&format!("Invalid shape {invalid}")));
        assert!(error.to_string().contains("dtype must be one of"));
    }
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

#[test]
fn tools_frontend_descriptors_validate_before_native_boundaries() {
    let kwargs = IndexMap::new();
    let distribution = get_scipy_distribution("poisson", &kwargs).unwrap();
    assert!(distribution.discrete);
    assert!(evaluate_bias("poisson", &kwargs, 0, 0, "int32", &[0.5]).is_err());
    assert!(evaluate_bias("poisson", &kwargs, 10, 0, "int32", &[1.5]).is_err());
    assert!(evaluate_bias("poisson", &kwargs, 10, 0, "int32", &[0.5]).is_err());

    let result = EvaluationResult {
        sampler_name: "poisson".into(),
        kwargs,
        num_samples: 10,
        seed: 0,
        dtype: "int32".into(),
        quantiles: vec![0.5],
        results: vec![QuantileResult {
            quantile: 0.5,
            empirical: 1.0,
            analytical: 1.0,
            abs_error: 0.0,
            rel_error: 0.0,
            std_error: 0.1,
            z_score: 0.0,
        }],
        max_abs_error: 0.0,
        max_rel_error: 0.0,
        max_z_score: 0.0,
    };
    assert!(format_table_output(&result).contains("Sampler Bias Evaluation: jax.random.poisson"));

    let entries = vec![
        jax::tools::pgo_nsys_converter::KernelProfileEntry { name: "gemm".into(), duration_ns: 100 },
        jax::tools::pgo_nsys_converter::KernelProfileEntry { name: "gemm".into(), duration_ns: 50 },
    ];
    assert!(format_cost_lines(&entries).contains("cost_us: 0.1"));
}
