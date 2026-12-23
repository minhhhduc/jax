use jaxlib::mlir::{
    Attribute, Context, DialectRegistry, DenseI32ArrayAttr, DenseI64ArrayAttr, Module, Operation,
    Traceback, Type, Value,
};
use jaxlib::mlir::_mlir_libs::{
    _jax_mlir_ext, _mosaic_gpu_ext, _thunky_ext, _tpu_ext, _triton_ext, normalize_stubs,
    stubgen_runner,
};
use _mosaic_gpu_ext::CopyPartitionAttrInterface;

#[test]
fn mlir_extension_contracts_preserve_descriptors() {
    let mut registry = DialectRegistry::default();
    _jax_mlir_ext::register_dialects(&mut registry, true).unwrap();
    assert_eq!(registry.registered, ["upstream", "pipelines"]);

    let value = _jax_mlir_ext::arith_constant(7_i64, Type::new("i32"));
    assert_eq!(value.literal.as_deref(), Some("7"));
    assert_eq!(
        _jax_mlir_ext::arith_constant(true, Type::new("i1")).literal.as_deref(),
        Some("true")
    );
    assert_eq!(
        _jax_mlir_ext::arith_constant(3.14_f64, Type::new("f32")).literal.as_deref(),
        Some("3.14")
    );
    let args = vec![
        Value {
            type_: Type::new("tensor<2x3xf32>"),
            literal: None,
        },
        Value {
            type_: Type::new("tensor<2x3xf32>"),
            literal: None,
        },
    ];
    assert_eq!(
        _jax_mlir_ext::inlined_func_call(&Operation::default(), &args, None),
        args
    );
    let cache = _jax_mlir_ext::TracebackToLocationCache::new(
        |_traceback: &Traceback| "file.py".to_owned(),
        4,
        Some(Context::default()),
    );
    assert_eq!(cache.get(&Traceback { spelling: "loc".into() }).spelling, "loc");

    let barrier = _mosaic_gpu_ext::BarrierType::get(true, None);
    assert!(barrier.orders_tensor_core);
    assert_eq!(
        _mosaic_gpu_ext::TileTransformAttr::get(
            DenseI32ArrayAttr { values: vec![2, 4] },
            None,
        )
        .tiling
        .values,
        [2, 4]
    );
    assert_eq!(
        _mosaic_gpu_ext::WGStridedFragLayoutAttr::get(
            DenseI64ArrayAttr { values: vec![8, 8] },
            4,
            None,
        )
        .vector_size,
        4
    );
    assert_eq!(
        _mosaic_gpu_ext::CopyPartitionedAttr::get(1, None).typeid(),
        11
    );

    let mut operation = Operation::default();
    operation.communication = (true, false);
    operation.debug_locations = b"loc".to_vec();
    assert_eq!(_tpu_ext::private_has_communication(&operation), (true, false));
    _tpu_ext::private_set_arg_attr(&mut operation, 0, "x", Attribute::new("i32"));
    assert_eq!(_tpu_ext::private_unzip_debug_locations(&operation), b"loc");

    let pointer = _triton_ext::PointerType::get(Type::new("f32"), 3);
    assert_eq!(pointer.address_space, 3);
    assert!(_triton_ext::PointerType::isinstance(&pointer.type_));
}

#[test]
fn mlir_tools_and_native_boundaries_are_explicit() {
    let normalized = normalize_stubs::normalize(
        "import mlir._mlir_libs._mlir.ir\nfrom mlir import ir\n",
        true,
    );
    assert_eq!(normalized, "from jaxlib.mlir import ir\n");

    let options = stubgen_runner::parse_args([
        "--module".to_owned(),
        "jaxlib.mlir".to_owned(),
        "--output".to_owned(),
        "out".to_owned(),
    ])
    .unwrap();
    assert_eq!(options.module, "jaxlib.mlir");
    assert_eq!(options.output.to_string_lossy(), "out");
    assert_eq!(
        stubgen_runner::run(&options),
        Err(stubgen_runner::StubgenError::NativeToolUnavailable)
    );

    assert!(_thunky_ext::jax_executable_to_mlir(b"executable", None).is_err());
    assert_eq!(_thunky_ext::mlir_buffer_type(8, None).spelling, "!thunky.buffer<8>");
    assert_eq!(_thunky_ext::mlir_token_type(None).spelling, "!thunky.token");
    assert_eq!(
        _tpu_ext::Float8EXMYType::get(Some(Type::new("float8_e4m3")), None)
            .underlying_type
            .spelling,
        "float8_e4m3"
    );
    assert!(_triton_ext::infer_reduce_op_encoding(&Attribute::new("enc"), -1).is_none());
    assert_eq!(
        _mosaic_gpu_ext::get_or_set_dump_options(&Module::default()),
        _mosaic_gpu_ext::DumpOptions::default()
    );
}
