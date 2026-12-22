use jax::_src::internal_test_util::export_back_compat_test_data::pallas::{
    mosaic_boolean_constant, mosaic_gpu_add_one, mosaic_matmul, mosaic_semaphore_dma,
};

#[test]
fn pallas_tpu_fixture_contracts_preserve_shapes_dates_and_versions() {
    let boolean = mosaic_boolean_constant::data_2026_02_17();
    assert_eq!(boolean.platform, "tpu");
    assert_eq!(boolean.serialized_date, "2026-02-18");
    assert_eq!(boolean.expected_outputs[0].shape, Vec::<usize>::new());
    assert_eq!(boolean.xla_call_module_version, 10);

    let matmul = mosaic_matmul::data_2024_09_24();
    assert_eq!(matmul.inputs.len(), 0);
    assert_eq!(matmul.expected_outputs[0].shape, [64, 16]);
    assert_eq!(matmul.xla_call_module_version, 9);

    let semaphore = mosaic_semaphore_dma::semaphore_and_dma_2024_04_22();
    assert_eq!(semaphore.custom_call_targets, ["tpu_custom_call"]);
    assert_eq!(semaphore.expected_outputs[0].dtype, "f32");
    assert_eq!(semaphore.serialized_date, "2024-04-22");
}

#[test]
fn pallas_mosaic_gpu_fixture_contracts_preserve_all_source_dates() {
    let current = mosaic_gpu_add_one::data_2026_02_18();
    assert_eq!(current.inputs[0].shape, [256]);
    assert_eq!(current.expected_outputs[0].shape, [256]);

    let allocation = mosaic_gpu_add_one::data_2025_09_07();
    assert_eq!(allocation.custom_call_targets, ["AllocateBuffer", "mosaic_gpu_v2"]);
    assert_eq!(allocation.inputs[0].shape, [128]);

    let latest = mosaic_gpu_add_one::data_2026_06_12();
    assert_eq!(latest.platform, "cuda");
    assert_eq!(latest.expected_outputs[0].shape, [128]);
    assert_eq!(latest.serialized_date, "2026-06-12");
}
