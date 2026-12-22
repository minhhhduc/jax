use jax::_src::internal_test_util::export_back_compat_test_data::{
    cpu_eig_lapack_geev, cpu_tridiagonal_lapack_sytrd_hetrd, export_with_specified_sharding,
    export_with_unspecified_sharding,
};

#[test]
fn eig_and_tridiagonal_fixture_contracts_preserve_result_layouts() {
    let eig = cpu_eig_lapack_geev::data_2024_08_19();
    assert_eq!(eig.len(), 4);
    assert_eq!(eig["c128"].inputs.len(), 0);
    assert_eq!(eig["c128"].expected_outputs[0].shape, [4]);
    assert_eq!(eig["c128"].expected_outputs[1].shape, [4, 4]);
    assert_eq!(eig["f32"].expected_outputs[0].dtype, "c64");
    assert_eq!(eig["f64"].custom_call_targets, ["lapack_dgeev_ffi"]);

    let tridiagonal = cpu_tridiagonal_lapack_sytrd_hetrd::data_2024_12_01();
    assert_eq!(tridiagonal["c64"].expected_outputs.len(), 4);
    assert_eq!(tridiagonal["c64"].expected_outputs[0].shape, [2, 4, 4]);
    assert_eq!(tridiagonal["c64"].expected_outputs[2].shape, [2, 3]);
    assert_eq!(tridiagonal["f32"].custom_call_targets, ["lapack_ssytrd_ffi"]);
}

#[test]
fn sharding_serialization_versions_preserve_all_entries() {
    let specified: Vec<_> = export_with_specified_sharding::serializations()
        .into_iter()
        .map(|fixture| fixture.serialization_version)
        .collect();
    let unspecified: Vec<_> = export_with_unspecified_sharding::serializations()
        .into_iter()
        .map(|fixture| fixture.serialization_version)
        .collect();
    assert_eq!(specified, [6, 8, 11, 12]);
    assert_eq!(unspecified, [6, 8, 11, 12]);
}
