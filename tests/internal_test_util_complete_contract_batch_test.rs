use jax::_src::internal_test_util::{
    export_back_compat_test_data as fixtures,
    export_back_compat_test_util::{CompatDataNest, CompatTestBase},
};

fn assert_valid(data: &jax::_src::internal_test_util::export_back_compat_test_util::CompatTestData) {
    data.validate().unwrap();
}

#[test]
fn representative_fixture_families_preserve_frontend_descriptors() {
    for data in fixtures::cpu_digamma::data_2026_10_26().values() {
        assert_valid(data);
    }
    for data in fixtures::cuda_digamma::data_2026_10_26().values() {
        assert_valid(data);
    }
    for data in fixtures::rocm_cholesky_solver_potrf::data_2026_02_05().values() {
        assert_valid(data);
    }
    assert_valid(&fixtures::tpu_ApproxTopK::data_2023_04_17());
    assert_valid(&fixtures::pallas::mosaic_boolean_constant::data_2026_02_17());
    assert!(!fixtures::export_with_memory_space::serializations().is_empty());
}

#[test]
fn compatibility_helpers_validate_nested_fixture_requests() {
    let base = CompatTestBase::new("cpu");
    let data = base.starter_data(vec![]);
    let nested = CompatDataNest::List(vec![CompatDataNest::Map(std::collections::BTreeMap::from([
        ("data".to_owned(), CompatDataNest::Data(data.clone())),
    ]))]);
    assert_eq!(base.load_testdata_nested(&nested).unwrap(), [data]);
}
