use jax::_src::internal_test_util::export_back_compat_test_data::{
    cpu_cholesky_lapack_potrf, cpu_lu_lapack_getrf, cpu_qr_lapack_geqrf,
};

#[test]
fn cholesky_and_lu_fixture_contracts_preserve_source_metadata() {
    let cholesky = cpu_cholesky_lapack_potrf::data_2024_05_31();
    assert_eq!(cholesky.len(), 4);
    assert_eq!(cholesky["c128"].custom_call_targets, ["lapack_zpotrf_ffi"]);
    assert_eq!(cholesky["f32"].inputs[0].shape, [4, 4]);
    assert_eq!(cholesky["f64"].xla_call_module_version, 9);

    let lu = cpu_lu_lapack_getrf::data_2024_05_31();
    assert_eq!(lu["f64"].custom_call_targets, ["lapack_dgetrf_ffi"]);
    assert!(lu["f64"].inputs.is_empty());
    assert_eq!(lu["f64"].expected_outputs[0].shape, [3, 3]);
}

#[test]
fn qr_fixture_contract_preserves_two_custom_calls_and_outputs() {
    let qr = cpu_qr_lapack_geqrf::data_2025_04_02();
    assert_eq!(qr.len(), 4);
    assert_eq!(qr["c64"].custom_call_targets, ["lapack_cgeqrf_ffi", "lapack_cungqr_ffi"]);
    assert_eq!(qr["c64"].expected_outputs.len(), 2);
    assert_eq!(qr["c64"].expected_outputs[0].shape, [3, 3]);
    assert_eq!(qr["c64"].serialized_date, "2025-04-02");
}
