use jax::_src::internal_test_util::export_back_compat_test_data::{
    cpu_hessenberg_lapack_gehrd, cpu_schur_lapack_gees, cpu_tridiagonal_solve_lapack_gtsv,
};

#[test]
fn hessenberg_and_schur_fixture_contracts_preserve_shapes() {
    let hessenberg = cpu_hessenberg_lapack_gehrd::data_2024_08_31();
    assert_eq!(hessenberg["c128"].inputs.len(), 0);
    assert_eq!(hessenberg["c128"].expected_outputs[0].shape, [2, 4, 4]);
    assert_eq!(hessenberg["c128"].expected_outputs[1].shape, [2, 3]);
    assert_eq!(hessenberg["f32"].custom_call_targets, ["lapack_sgehrd_ffi"]);

    let schur = cpu_schur_lapack_gees::data_2024_11_29();
    assert_eq!(schur["f64"].inputs[0].shape, [4, 4]);
    assert_eq!(schur["f64"].expected_outputs.len(), 2);
    assert_eq!(schur["f64"].serialized_date, "2024-12-02");
}

#[test]
fn tridiagonal_fixture_contract_preserves_all_inputs_and_target() {
    let fixtures = cpu_tridiagonal_solve_lapack_gtsv::data_2025_01_09();
    let f64 = &fixtures["f64"];
    assert_eq!(f64.inputs.len(), 4);
    assert_eq!(f64.inputs[0].shape, [2, 4]);
    assert_eq!(f64.inputs[3].shape, [2, 4, 3]);
    assert_eq!(f64.expected_outputs[0].shape, [2, 4, 3]);
    assert_eq!(f64.custom_call_targets, ["lapack_dgtsv_ffi"]);
}
