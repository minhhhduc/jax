use jax::_src::internal_test_util::export_back_compat_test_data::{
    cuda_lu_pivots_to_permutation, cuda_svd_cusolver_gesvd, cuda_threefry2x32,
    cuda_tridiagonal_cusolver_sytrd, cuda_tridiagonal_solve,
};

#[test]
fn nested_svd_and_cuda_descriptor_contracts_preserve_shapes() {
    let svd = cuda_svd_cusolver_gesvd::data_2024_10_08();
    assert_eq!(svd.len(), 2);
    assert_eq!(svd["jacobi"].len(), 4);
    assert_eq!(svd["jacobi"]["c128"].inputs[0].shape, [2, 4, 4]);
    assert_eq!(svd["jacobi"]["c128"].expected_outputs[1].shape, [2, 4]);
    assert_eq!(svd["jacobi"]["c128"].expected_outputs[1].dtype, "f64");
    assert_eq!(svd["qr"]["f32"].custom_call_targets, ["cusolver_gesvd_ffi"]);

    let pivots = cuda_lu_pivots_to_permutation::data_2025_04_01();
    assert_eq!(pivots["default"].expected_outputs[0].shape, [2, 3, 8]);
    assert_eq!(pivots["default"].expected_outputs[0].dtype, "i32");

    let threefry = cuda_threefry2x32::data_2024_07_30();
    assert_eq!(threefry["default"].inputs[0].dtype, "u32");
    assert_eq!(threefry["default"].expected_outputs[0].shape, [2, 4]);
}

#[test]
fn cuda_tridiagonal_contracts_preserve_complex_and_real_result_dtypes() {
    let sytrd = cuda_tridiagonal_cusolver_sytrd::data_2025_01_09();
    assert_eq!(sytrd["c64"].expected_outputs[0].dtype, "c64");
    assert_eq!(sytrd["c64"].expected_outputs[1].dtype, "f32");
    assert_eq!(sytrd["c64"].expected_outputs[3].shape, [2, 3]);

    let solve = cuda_tridiagonal_solve::data_2025_06_16();
    assert_eq!(solve["f64"].inputs.len(), 4);
    assert_eq!(solve["f64"].inputs[3].shape, [3, 1]);
    assert_eq!(solve["f64"].expected_outputs[0].shape, [3, 1]);
    assert_eq!(solve["f64"].custom_call_targets, ["cusparse_gtsv2_ffi"]);
}
