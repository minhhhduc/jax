use jax::experimental::jax2tf::{
    add_to_call_tf_concrete_function_list, build_xla_call_module_descriptor, call_tf,
    call_tf_abstract_eval, check_tf_result, convert, emit_tf_embedded_graph_custom_call,
    has_jax2tf_export, inside_call_tf, is_inside_call_tf, shard_value_contract,
    split_to_logical_devices, CallTfEffect, CallTfLoweringDescriptor, CallTfOptions, ConvertOptions,
    PolyDim, PolyShape, TfResultContract, TfShapeDtypeStruct,
};
use jax::export::{DisabledSafetyCheck, Exported};
use jax::_src::core::{CoreIrError, SourceErrorClass};

fn exported(version: u32) -> Exported {
    Exported {
        fun_name: "f".to_owned(),
        in_tree: "()".to_owned(),
        in_avals: Vec::new(),
        out_tree: "()".to_owned(),
        out_avals: Vec::new(),
        nr_devices: 1,
        platforms: vec!["cpu".to_owned()],
        ordered_effects: Vec::new(),
        unordered_effects: Vec::new(),
        disabled_safety_checks: vec![DisabledSafetyCheck::platform()],
        mlir_module_serialized: vec![1, 2, 3],
        calling_convention_version: version,
        module_kept_var_idx: Vec::new(),
        uses_global_constants: false,
    }
}

#[test]
fn convert_and_polyshape_contracts_validate_source_options() {
    let shape = PolyShape::new(vec![
        PolyDim::Symbol("batch".to_owned()),
        PolyDim::Ellipsis,
        PolyDim::Placeholder,
    ])
    .unwrap();
    assert_eq!(shape.to_string(), "(batch, ..., _)");
    assert_eq!(PolyShape::parse("(batch, ...)").unwrap().dims().len(), 2);
    assert!(convert(ConvertOptions::default().with_platforms(["bad"])).is_err());
    let converted = convert(ConvertOptions::default().with_gradient(false)).unwrap();
    assert!(!converted.options.with_gradient);
    assert!(converted.invoke_without_tensorflow().is_err());
    assert!(has_jax2tf_export("call_tf"));
}

#[test]
fn call_tf_effect_shape_and_lowering_contracts_are_stable() {
    let spec = TfShapeDtypeStruct::new([Some(2), None], "float32").unwrap();
    let options = CallTfOptions {
        output_shape_dtype: Some(spec.clone()),
        ..CallTfOptions::default()
    };
    let descriptor = call_tf(options.clone()).unwrap();
    assert_eq!(descriptor.effect, Some(CallTfEffect::Unordered));
    assert_eq!(call_tf_abstract_eval(&options, None).unwrap().0, vec![spec.clone()]);
    assert_eq!(CallTfLoweringDescriptor::new("cuda", &options, false).unwrap().tf_platform, "GPU");
    let error = CallTfLoweringDescriptor::new("cpu", &CallTfOptions { ordered: true, ..options }, false)
        .unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::NotImplementedError));
    assert!(call_tf_abstract_eval(&CallTfOptions::default(), Some(&[spec])).is_err());
    assert!(check_tf_result(
        0,
        &TfResultContract { dtype: "float64".to_owned(), shape: vec![Some(2), Some(3)] },
        None,
    )
    .is_ok());
}

#[test]
fn xla_call_module_and_provider_boundaries_preserve_descriptors() {
    let descriptor = build_xla_call_module_descriptor(&exported(10), 10, ["tf_fn"]).unwrap();
    assert_eq!(descriptor.platforms, vec!["CPU"]);
    assert!(descriptor.use_shardy_partitioner);
    assert_eq!(descriptor.disabled_checks, vec!["platform"]);
    assert_eq!(build_xla_call_module_descriptor(&exported(10), 9, std::iter::empty::<String>()).unwrap_err().source_class(), Some(SourceErrorClass::NotImplementedError));

    let tile = split_to_logical_devices(Some(&[2, 2])).unwrap();
    assert_eq!(tile.devices, vec![0, 1, 2, 3]);
    assert!(split_to_logical_devices(None).unwrap().replicated);
    assert!(shard_value_contract(false, true).is_err());

    let mut names = vec!["a".to_owned()];
    assert_eq!(add_to_call_tf_concrete_function_list("a", &mut names), 0);
    assert_eq!(add_to_call_tf_concrete_function_list("b", &mut names), 1);
    assert_eq!(emit_tf_embedded_graph_custom_call("b", Some(&mut names), true, false).unwrap().called_index, 1);
    assert!(emit_tf_embedded_graph_custom_call("c", None, false, false).is_err());
}

#[test]
fn call_tf_context_is_thread_local_and_restores() {
    assert!(!is_inside_call_tf());
    {
        let _guard = inside_call_tf();
        assert!(is_inside_call_tf());
    }
    assert!(!is_inside_call_tf());
    assert!(matches!(
        jax::experimental::jax2tf::to_jax_dtype("string"),
        Err(CoreIrError::Source(error)) if error.class() == SourceErrorClass::TypeError
    ));
}
