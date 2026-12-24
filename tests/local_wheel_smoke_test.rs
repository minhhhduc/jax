//! Port of `jax/tests/local_wheel_smoke_test.py` (Python-free crate smoke test).

#[path = "../ci/parse_wheel_metadata.rs"]
#[allow(dead_code)]
mod parse_wheel_metadata;

use std::fs;

#[test]
fn rust_jax_crate_links_without_python_runtime() {
    assert_eq!(jax::_src::numpy::array_api_metadata::ARRAY_API_VERSION, "2025.12");
}

#[test]
fn local_wheel_metadata_contract_rejects_conflicting_versions() {
    let root = std::env::temp_dir().join(format!("rust_jax_wheels_{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("jax-0.12.1-py3-none-any.whl"), b"wheel").unwrap();
    fs::write(root.join("jaxlib-0.12.1-cp312-cp312-manylinux.whl"), b"wheel").unwrap();
    let versions = parse_wheel_metadata::parse_expected_wheel_versions(&root).unwrap();
    assert_eq!(versions.get("jax"), Some(&"0.12.1".to_owned()));
    assert_eq!(versions.get("jaxlib"), Some(&"0.12.1".to_owned()));

    fs::write(root.join("jax-0.12.2-py3-none-any.whl"), b"wheel").unwrap();
    assert!(parse_wheel_metadata::parse_expected_wheel_versions(&root).is_err());
    let _ = fs::remove_dir_all(root);
}
