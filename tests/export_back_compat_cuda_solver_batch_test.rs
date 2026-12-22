use jax::_src::internal_test_util::export_back_compat_test_data::{
    cuda_cholesky_solver_potrf, cuda_eigh_cusolver_syev, cuda_lu_cusolver_getrf,
    cuda_qr_cusolver_geqrf,
};

#[test]
fn cuda_solver_fixture_contracts_preserve_platform_shapes_and_targets() {
    let cholesky = cuda_cholesky_solver_potrf::data_2025_10_15();
    assert_eq!(cholesky["c128"].platform, "cuda");
    assert_eq!(cholesky["c128"].inputs[0].shape, [4, 4]);
    assert_eq!(cholesky["c128"].expected_outputs[0].dtype, "c128");
    assert_eq!(cholesky["f32"].xla_call_module_version, 10);

    let eigh = cuda_eigh_cusolver_syev::data_2024_09_30();
    assert_eq!(eigh["c64"].expected_outputs[0].shape, [4, 4]);
    assert_eq!(eigh["c64"].expected_outputs[1].dtype, "f32");
    assert_eq!(eigh["f64"].custom_call_targets, ["cusolver_syevd_ffi"]);
}

#[test]
fn cuda_lu_and_qr_fixture_contracts_preserve_result_dtypes() {
    let lu = cuda_lu_cusolver_getrf::data_2024_08_19();
    assert_eq!(lu["c128"].expected_outputs[0].shape, [3, 4]);
    assert_eq!(lu["c128"].expected_outputs[1].dtype, "i32");
    assert_eq!(lu["f32"].custom_call_targets, [
        "cu_lu_pivots_to_permutation",
        "cusolver_getrf_ffi"
    ]);

    let qr = cuda_qr_cusolver_geqrf::data_2024_09_26();
    assert_eq!(qr["c64"].expected_outputs[0].shape, [2, 3, 3]);
    assert_eq!(qr["c64"].expected_outputs[1].dtype, "c64");
    assert_eq!(qr["c64"].custom_call_targets, [
        "cusolver_geqrf_ffi",
        "cusolver_orgqr_ffi"
    ]);
}
