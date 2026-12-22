use jax::_src::internal_test_util::export_back_compat_test_data::{
    gpu_eigh_solver_syev, shardy_sharding_ops_with_different_meshes,
    tpu_stablehlo_dynamic_reduce_window,
};

#[test]
fn residual_gpu_and_shardy_fixture_contracts_preserve_dtypes_and_meshes() {
    let eigh = gpu_eigh_solver_syev::data_2026_02_16();
    assert_eq!(eigh.len(), 4);
    assert_eq!(eigh["f32"].expected_outputs[0].shape, [4, 4]);
    assert_eq!(eigh["c64"].expected_outputs[0].dtype, "c64");
    assert_eq!(eigh["c64"].expected_outputs[1].dtype, "f32");
    assert_eq!(eigh["c128"].expected_outputs[1].dtype, "f64");
    assert_eq!(eigh["f64"].custom_call_targets, ["hipsolver_syevd_ffi"]);

    let shardy = shardy_sharding_ops_with_different_meshes::data_2025_06_30();
    assert_eq!(shardy.inputs[0].shape, [2, 4]);
    assert_eq!(shardy.nr_devices, 2);
    assert_eq!(shardy.custom_call_targets.len(), 0);
    assert_eq!(shardy.xla_call_module_version, 9);
}

#[test]
fn dynamic_reduce_window_fixture_contracts_preserve_unary_and_variadic_shapes() {
    let data = tpu_stablehlo_dynamic_reduce_window::data_2023_06_17();
    assert_eq!(data["unary"].inputs[0].shape, [3, 4]);
    assert_eq!(data["unary"].expected_outputs[0].shape, [3, 4]);
    assert_eq!(data["variadic"].inputs[1].dtype, "i32");
    assert_eq!(data["variadic"].expected_outputs[0].shape, [2, 2]);
    assert_eq!(data["variadic"].expected_outputs[1].dtype, "i32");
}
