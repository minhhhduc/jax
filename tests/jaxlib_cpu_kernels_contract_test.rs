use jaxlib::{cpu, cpu_sparse};

#[test]
fn cpu_math_registration_contract_matches_native_targets() {
    let registrations = cpu::_math::registrations();
    assert_eq!(registrations.len(), 2);
    assert_eq!(registrations[0].target, "cpu_lgamma_ffi");
    assert_eq!(registrations[1].target, "cpu_digamma_ffi");
    assert!(registrations.iter().all(|registration| registration.api_version == 1));
}

#[test]
fn cpu_sparse_registration_contract_matches_native_target() {
    let registrations = cpu::_sparse::registrations();
    assert_eq!(registrations.len(), 1);
    assert_eq!(registrations[0].target, "cpu_csr_sparse_dense_ffi");
    assert_eq!(cpu_sparse::registrations(), registrations);
    assert_eq!(registrations[0].api_version, 1);
}
