use jax::_src::lib;

#[test]
fn lib_bootstrap_and_native_module_contracts() {
    assert!(lib::has_lib_export("check_jaxlib_version"));
    assert_eq!(
        lib::cuda_path_from_environment(Some("/opt/cuda"), None)
            .unwrap()
            .to_str(),
        Some("/opt/cuda")
    );

    assert!(lib::mosaic_gpu::bindings_error().is_some());
    assert!(!lib::mosaic_gpu::bindings_available());
    assert!(lib::triton::dialect_available());
    assert_eq!(lib::triton::dialect_registration().namespace, "triton");
}

#[test]
fn profiler_contract_preserves_lifecycle_and_exports() {
    use lib::_profiler::{
        ProfilerSession, TraceMe, active_server_port, clear_metadata, has_profiler_export,
        set_metadata, start_server, stop_server,
    };

    assert!(has_profiler_export("ProfilerSession"));
    stop_server();
    let server = start_server(19090).unwrap();
    assert_eq!(server.port(), 19090);
    assert_eq!(active_server_port(), Some(19090));
    drop(server);
    assert!(active_server_port().is_none());

    set_metadata("key", "value");
    clear_metadata();
    let mut trace = TraceMe::new("contract");
    trace.set_metadata([(String::from("phase"), String::from("test"))]);
    assert!(!TraceMe::is_enabled());
    trace.exit();
    let _session = ProfilerSession::new(None);
}

#[test]
fn mlir_dialect_lazy_exports_match_source_names() {
    for name in [
        "_gpu_ops_gen",
        "arith",
        "cf",
        "gpu",
        "llvm",
        "mhlo",
        "nvgpu",
        "nvvm",
        "hlo",
        "lib",
    ] {
        assert!(lib::mlir::dialects::has_dialect_export(name), "missing {name}");
    }
    assert!(lib::mlir::has_mlir_export("dialects"));
    assert_eq!(lib::mlir::dialects::gpu::DIALECT_NAMESPACE, "gpu");
    assert_eq!(lib::mlir::dialects::hlo::DIALECT_NAMESPACE, "stablehlo");
}
