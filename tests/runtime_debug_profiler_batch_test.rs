use jax::_src::debugging::{debug_log, registered_debug_effect_sets};
use jax::_src::profiler::{ProfileOptions, ProfileSession, TraceAnnotation};

#[test]
fn debugging_registers_all_source_effect_sets_and_log_aliases_print() {
    assert_eq!(registered_debug_effect_sets().len(), 6);
    let spec = debug_log("value={}", 1, true, false).unwrap();
    assert!(spec.ordered);
    assert_eq!(spec.placeholder_count, 1);
}

#[test]
fn profiler_options_and_frontend_descriptors_preserve_source_fields() {
    let options = ProfileOptions {
        include_dataset_ops: true,
        enable_hlo_proto: true,
        start_timestamp_ns: 7,
        duration_ms: 9,
        repository_path: "repo".into(),
        raise_error_on_start_failure: true,
        session_id: "session".into(),
        ..ProfileOptions::default()
    };
    assert!(options.include_dataset_ops);
    assert_eq!(options.session_id, "session");

    let session = ProfileSession::new_with_options(Some("profiles"), true, false, Some(options));
    assert!(session.create_perfetto_link);
    assert!(session.create_perfetto_trace);

    let mut annotation = TraceAnnotation::new("step");
    annotation.set_metadata("phase", "compile");
    assert_eq!(annotation.metadata.get("phase").map(String::as_str), Some("compile"));
}
