use jax::_src::internal_test_util::export_back_compat_test_data::{
    cpu_eigh_lapack_syev, cpu_svd_lapack_gesdd, cpu_triangular_solve_blas_trsm,
};

#[test]
fn eigh_fixture_contract_preserves_output_shapes_and_dtypes() {
    let fixtures = cpu_eigh_lapack_syev::data_2024_08_19();
    assert_eq!(fixtures.len(), 4);
    assert_eq!(fixtures["c128"].custom_call_targets, ["lapack_zheevd_ffi"]);
    assert_eq!(fixtures["c128"].expected_outputs[0].shape, [8, 8]);
    assert_eq!(fixtures["c128"].expected_outputs[0].dtype, "c128");
    assert_eq!(fixtures["c128"].expected_outputs[1].dtype, "f64");
}

#[test]
fn svd_and_triangular_solve_fixture_contracts_preserve_descriptors() {
    let svd = cpu_svd_lapack_gesdd::data_2024_08_13();
    assert_eq!(svd["f64"].inputs[0].shape, [2, 4, 4]);
    assert_eq!(svd["f64"].expected_outputs.len(), 3);
    assert_eq!(svd["f64"].expected_outputs[1].shape, [2, 4]);
    assert_eq!(svd["c64"].custom_call_targets, ["lapack_cgesdd_ffi"]);

    let solve = cpu_triangular_solve_blas_trsm::data_2025_10_20();
    assert_eq!(solve["f32"].inputs[0].shape, [4, 4]);
    assert_eq!(solve["f32"].inputs[1].shape, [4, 5]);
    assert_eq!(solve["f32"].expected_outputs[0].shape, [4, 5]);
    assert_eq!(solve["c128"].xla_call_module_version, 10);
}
