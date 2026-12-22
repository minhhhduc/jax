use jax::_src::internal_test_util::export_back_compat_test_data::{
    rocm_lu_pivots_to_permutation, rocm_threefry2x32, rocm_tridiagonal_hipsolver_sytrd,
};

#[test]
fn rocm_aux_fixture_contracts_preserve_shapes_targets_and_dtypes() {
    let lu = rocm_lu_pivots_to_permutation::data_2026_02_04();
    assert_eq!(lu["default"].expected_outputs[0].shape, [2, 3, 8]);
    assert_eq!(lu["default"].expected_outputs[0].dtype, "i32");
    assert_eq!(lu["default"].custom_call_targets, ["hip_lu_pivots_to_permutation"]);

    let threefry = rocm_threefry2x32::data_2026_02_05();
    assert_eq!(threefry["default"].inputs[0].shape, [2]);
    assert_eq!(threefry["default"].inputs[0].dtype, "u32");
    assert_eq!(threefry["default"].expected_outputs[0].shape, [2, 4]);
}

#[test]
fn rocm_tridiagonal_fixture_contracts_preserve_complex_real_outputs() {
    let data = rocm_tridiagonal_hipsolver_sytrd::data_2026_02_04();
    assert_eq!(data.len(), 4);
    assert_eq!(data["f32"].expected_outputs[2].shape, [2, 3]);
    assert_eq!(data["c64"].expected_outputs[0].dtype, "c64");
    assert_eq!(data["c64"].expected_outputs[1].dtype, "f32");
    assert_eq!(data["c128"].expected_outputs[1].dtype, "f64");
    assert_eq!(data["c128"].expected_outputs[3].dtype, "c128");
}
