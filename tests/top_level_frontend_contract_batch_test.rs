use jax::{api_util, avals, collect_profile, core, debug, distributed, export, profiler, random, r#ref, stages, test_util};

#[test]
fn top_level_facades_cover_the_active_source_modules() {
    assert!(api_util::has_api_util_export("shaped_abstractify"));
    assert!(avals::has_avals_export("AvalDType"));
    assert!(core::has_core_export("eval_jaxpr"));
    assert!(debug::has_debug_export("visualize_sharding"));
    assert!(distributed::has_distributed_export("initialize"));
    assert!(export::has_export_export("deserialize"));
    assert!(profiler::has_profiler_export("start_trace"));
    assert!(random::has_random_export("split"));
    assert!(r#ref::has_ref_export("swap"));
    assert!(stages::has_stages_export("Compiled"));
    assert!(test_util::has_test_util_export("check_grads"));
    assert!(jax::has_jax_export("Array"));
}

#[test]
fn collect_profile_frontend_parsers_match_source() {
    use collect_profile::{XprofValue, _parse_xprof_flags, _strip_addresses, _strip_prefix};

    assert_eq!(_strip_prefix("grpc://host:9000", "grpc://"), "host:9000");
    assert_eq!(
        _strip_addresses("grpc://a,grpc://b,c", "grpc://"),
        "a,b,c"
    );
    assert_eq!(collect_profile::DEFAULT_NUM_TRACING_ATTEMPTS, 3);
    assert_eq!(collect_profile::GRPC_PREFIX, "grpc://");
    assert_eq!(
        _parse_xprof_flags(&["--enabled=true", "--count", "0x10", "--name=cpu", "--flag"])
            .unwrap(),
        [
            ("count".to_owned(), XprofValue::Int(16)),
            ("enabled".to_owned(), XprofValue::Bool(true)),
            ("flag".to_owned(), XprofValue::Bool(true)),
            ("name".to_owned(), XprofValue::String("cpu".to_owned())),
        ]
        .into_iter()
        .collect()
    );
    assert!(_parse_xprof_flags(&["positional"]).is_err());
}
