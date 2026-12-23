use jaxlib::{init, setup};

#[test]
fn jaxlib_setup_metadata_matches_source() {
    assert_eq!(setup::PROJECT_NAME, "jaxlib");
    assert_eq!(setup::DESCRIPTION, "XLA library for JAX");
    assert_eq!(setup::LONG_DESCRIPTION_FILE, "README.md");
    assert_eq!(setup::PACKAGES, &["jaxlib"]);
    assert_eq!(setup::PYTHON_REQUIRES, ">=3.12");
    assert_eq!(
        setup::INSTALL_REQUIRES,
        &["scipy>=1.14", "numpy>=2.0", "ml_dtypes>=0.5.0"]
    );
    assert!(setup::HAS_EXT_MODULES);
    assert!(!setup::ZIP_SAFE);
    assert_eq!(
        setup::distribution_version(None, None, None),
        init::__version__
    );
    assert!(setup::PACKAGE_DATA.contains(&"mlir/_mlir_libs/**/*.pyi"));
}

#[test]
fn jaxlib_setup_version_suffixes_remove_dots_in_source_order() {
    assert_eq!(
        setup::distribution_version(Some("12.9"), Some("9.10.1"), Some("6.2")),
        "0.12.1+cuda129-cudnn9101+rocm62"
    );
    assert_eq!(
        setup::distribution_version(Some("12.9"), None, Some("6.2")),
        "0.12.1+rocm62"
    );
    assert_eq!(
        setup::distribution_version(Some(""), Some("9"), None),
        "0.12.1"
    );
}
