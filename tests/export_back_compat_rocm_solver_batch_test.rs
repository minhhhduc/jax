use jax::_src::internal_test_util::export_back_compat_test_data::{
    rocm_cholesky_solver_potrf, rocm_eigh_hipsolver_syev, rocm_lu_rocsolver_getrf,
    rocm_qr_hipsolver_geqrf, rocm_svd_hipsolver_gesvd,
};

#[test]
fn rocm_solver_fixture_contracts_preserve_platform_shapes_and_versions() {
    let cholesky = rocm_cholesky_solver_potrf::data_2026_02_05();
    assert_eq!(cholesky["c128"].serialized_date, "2026-02-12");
    assert_eq!(cholesky["c128"].platform, "rocm");
    assert_eq!(cholesky["f32"].expected_outputs[0].shape, [4, 4]);
    assert_eq!(cholesky["f32"].xla_call_module_version, 10);

    let eigh = rocm_eigh_hipsolver_syev::data_2024_08_05();
    assert_eq!(eigh["f32_syevj"].expected_outputs[0].shape, [8, 8]);
    assert_eq!(eigh["f32_syevd"].expected_outputs[1].shape, [36]);
    assert_eq!(eigh["f64_syevd"].custom_call_targets, ["hipsolver_syevd"]);
}

#[test]
fn rocm_lu_qr_and_svd_fixture_contracts_preserve_targets_and_dtypes() {
    let lu = rocm_lu_rocsolver_getrf::data_2026_02_04();
    assert_eq!(lu["c64"].expected_outputs[0].shape, [3, 4]);
    assert_eq!(lu["c64"].expected_outputs[1].dtype, "i32");
    assert_eq!(lu["f32"].custom_call_targets, [
        "hip_lu_pivots_to_permutation",
        "hipsolver_getrf_ffi"
    ]);

    let qr = rocm_qr_hipsolver_geqrf::data_2026_02_04();
    assert_eq!(qr["c128"].expected_outputs[0].shape, [2, 3, 3]);
    assert_eq!(qr["c128"].custom_call_targets, [
        "hipsolver_geqrf_ffi",
        "hipsolver_orgqr_ffi"
    ]);

    let svd = rocm_svd_hipsolver_gesvd::data_2026_02_04();
    assert_eq!(svd.len(), 3);
    assert_eq!(svd["jacobi"]["c128"].expected_outputs[1].dtype, "f64");
    assert_eq!(svd["gesdd"]["f32"].custom_call_targets, ["hipsolver_gesdd_ffi"]);
}
