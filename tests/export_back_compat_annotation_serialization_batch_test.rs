use jax::_src::internal_test_util::export_back_compat_test_data::{
    annotate_data_placement, export_with_memory_space, export_with_multiple_meshes,
};

#[test]
fn annotate_data_placement_preserves_platform_dates_targets_and_shapes() {
    let tpu = annotate_data_placement::data_2025_04_07_tpu();
    assert_eq!(tpu["gspmd"].platform, "tpu");
    assert_eq!(tpu["gspmd"].serialized_date, "2025-04-07");
    assert_eq!(tpu["gspmd"].inputs[0].shape, [1]);
    assert_eq!(tpu["shardy"].custom_call_targets, [
        "annotate_device_placement",
        "xla.sdy.FuncResultSharding"
    ]);

    let rocm = annotate_data_placement::data_2026_02_04_rocm();
    assert_eq!(rocm["shardy"].platform, "rocm");
    assert_eq!(rocm["shardy"].inputs[0].shape, [2]);
    assert_eq!(rocm["shardy"].xla_call_module_version, 10);

    let device = annotate_data_placement::data_2026_03_24_tpu();
    assert!(device["shardy"].mlir_module_text.contains("device"));
    assert_eq!(device["shardy"].serialized_date, "2026-03-24");
}

#[test]
fn raw_serialization_fixture_versions_match_upstream_lists() {
    let memory: Vec<_> = export_with_memory_space::serializations()
        .into_iter()
        .map(|fixture| fixture.serialization_version)
        .collect();
    assert_eq!(memory, [6, 8, 11, 12]);

    let meshes: Vec<_> = export_with_multiple_meshes::serializations()
        .into_iter()
        .map(|fixture| fixture.serialization_version)
        .collect();
    assert_eq!(meshes, [9, 10, 11, 12]);
}
