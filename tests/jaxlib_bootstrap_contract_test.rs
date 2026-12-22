use jaxlib::{cpu_feature_guard, init};

#[test]
fn cpu_guard_and_version_exports_match_pinned_bootstrap_contract() {
    cpu_feature_guard::check_cpu_features()
        .expect("current Rust target must satisfy its compiled features");
    assert_eq!(init::__version__, "0.12.1");
    assert_eq!(init::_minimum_jaxlib_version, "0.12.1");
    assert_eq!(init::__version_info__, (0, 12, 1));
    assert_eq!(init::version(), init::__version__);
}
