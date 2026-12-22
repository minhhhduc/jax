use jax::_src::internal_test_util::export_back_compat_test_data::{
    tpu_ApproxTopK, tpu_Eigh, tpu_Lu, tpu_Qr, tpu_Sharding,
};

#[test]
fn tpu_solver_fixture_contracts_preserve_shapes_targets_and_versions() {
    let topk = tpu_ApproxTopK::data_2023_04_17();
    assert_eq!(topk.expected_outputs[0].shape, [3]);
    assert_eq!(topk.expected_outputs[1].dtype, "i32");
    assert_eq!(topk.xla_call_module_version, 4);

    let topk_v5 = tpu_ApproxTopK::data_2023_05_16();
    assert_eq!(topk_v5.expected_outputs.len(), 4);
    assert_eq!(topk_v5.xla_call_module_version, 5);

    let eigh = tpu_Eigh::data();
    assert_eq!(eigh.expected_outputs[0].shape, [8, 8]);
    assert_eq!(eigh.custom_call_targets, ["Eigh"]);

    let lu = tpu_Lu::data_2023_03_21();
    assert_eq!(lu.expected_outputs[0].shape, [3, 3]);
    assert_eq!(lu.expected_outputs[1].dtype, "i32");

    let qr = tpu_Qr::data_2023_03_17();
    assert_eq!(qr.custom_call_targets, ["ProductOfElementaryHouseholderReflectors", "Qr"]);
    assert_eq!(qr.expected_outputs[1].shape, [3, 3]);
}

#[test]
fn tpu_sharding_fixture_contracts_preserve_mesh_variants() {
    let data = tpu_Sharding::data_2025_06_30();
    assert_eq!(data["gspmd"].nr_devices, 2);
    assert_eq!(data["gspmd"].serialized_date, "2023-03-15");
    assert_eq!(data["gspmd"].custom_call_targets.len(), 3);
    assert_eq!(data["shardy"].custom_call_targets.len(), 0);
    assert_eq!(data["shardy"].xla_call_module_version, 9);
    assert_eq!(data["shardy"].expected_outputs[0].shape, [2, 4]);
}
