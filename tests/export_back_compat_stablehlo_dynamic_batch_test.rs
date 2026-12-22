use jax::_src::internal_test_util::export_back_compat_test_data::{
    stablehlo_dynamic_approx_top_k, stablehlo_dynamic_rng_bit_generator, stablehlo_dynamic_top_k,
};

#[test]
fn stablehlo_dynamic_approx_and_rng_contracts_preserve_shapes() {
    let approx = stablehlo_dynamic_approx_top_k::data_2024_05_30();
    assert_eq!(approx.inputs[0].shape, [24]);
    assert_eq!(approx.expected_outputs[0].shape, [20]);
    assert_eq!(approx.custom_call_targets, ["shape_assertion", "stablehlo.dynamic_approx_top_k"]);

    let rng = stablehlo_dynamic_rng_bit_generator::data_2023_06_17();
    assert_eq!(rng.inputs[0].dtype, "u32");
    assert_eq!(rng.inputs[1].shape, [2, 3]);
    assert_eq!(rng.expected_outputs[0].shape, [6, 4]);
    assert_eq!(rng.xla_call_module_version, 6);
}

#[test]
fn stablehlo_dynamic_top_k_contracts_preserve_versioned_targets() {
    let v6 = stablehlo_dynamic_top_k::data_2023_07_16();
    assert_eq!(v6.inputs[0].shape, [4, 3]);
    assert_eq!(v6.expected_outputs[1].dtype, "i32");
    assert_eq!(v6.custom_call_targets, ["stablehlo.dynamic_top_k"]);

    let v7 = stablehlo_dynamic_top_k::data_2023_08_11();
    assert_eq!(v7.custom_call_targets, ["shape_assertion", "stablehlo.dynamic_top_k"]);
    assert_eq!(v7.xla_call_module_version, 7);
}
