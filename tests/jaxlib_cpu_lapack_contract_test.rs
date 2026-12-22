use jaxlib::{cpu::_lapack, lapack};

#[test]
fn lapack_submodule_enums_match_native_contract() {
    assert_eq!(
        _lapack::eig::ComputationMode::kComputeEigenvectors.as_char(),
        'V'
    );
    assert_eq!(_lapack::eig::ComputationMode::kNoEigenvectors.as_char(), 'N');
    assert_eq!(
        _lapack::schur::ComputationMode::kComputeSchurVectors.as_char(),
        'V'
    );
    assert_eq!(
        _lapack::schur::ComputationMode::kNoComputeSchurVectors.as_char(),
        'N'
    );
    assert_eq!(_lapack::schur::Sort::kNoSortEigenvalues.as_char(), 'N');
    assert_eq!(_lapack::schur::Sort::kSortEigenvalues.as_char(), 'S');
    assert_eq!(_lapack::svd::ComputationMode::kComputeFullUVt.as_char(), 'A');
    assert_eq!(_lapack::svd::ComputationMode::kComputeMinUVt.as_char(), 'S');
    assert_eq!(_lapack::svd::ComputationMode::kNoComputeUVt.as_char(), 'N');
}

#[test]
fn lapack_registration_and_target_contract_is_complete() {
    let registrations = _lapack::registrations();
    assert_eq!(registrations.len(), 61);
    assert!(registrations.iter().all(|registration| registration.api_version == 1));
    assert!(registrations.iter().any(|registration| registration.target == "lapack_sgeev_ffi"));
    assert!(registrations.iter().any(|registration| registration.target == "tridiagonal_solve_perturbed_ffi"));
    assert_eq!(lapack::registrations(), registrations);
    assert_eq!(lapack::batch_partitionable_targets().len(), 61);
    assert_eq!(
        lapack::prepare_lapack_call("geev", "complex128").unwrap(),
        "lapack_zgeev"
    );
}
