#[path = "../build_wheel.rs"] mod build_wheel;
#[path = "../ci/parse_wheel_metadata.rs"] #[allow(dead_code)] mod parse_wheel_metadata;
#[path = "../conftest.rs"] #[allow(dead_code)] mod conftest;
#[path = "../setup.rs"] #[allow(dead_code)] mod setup;

use std::{collections::BTreeMap, fs};

#[test]
fn wheel_build_and_metadata_contracts_match_source() {
    let root = std::env::temp_dir().join(format!("rust_jax_ci_{}", std::process::id()));
    fs::create_dir_all(root.join("jax")).unwrap();
    fs::create_dir_all(root.join("external")).unwrap();
    fs::write(root.join("jax/a.py"), "x").unwrap();
    fs::write(root.join("external/b.py"), "x").unwrap();
    let copied = build_wheel::prepare_sources(&[root.join("jax/a.py"), root.join("external/b.py")], &root.join("out")).unwrap();
    assert_eq!(copied.len(), 1);
    let options = build_wheel::default_options("dist".into(), "abc".into());
    assert_eq!(build_wheel::plan(&options).unwrap().package_name, "jax");

    for name in ["jax-0.12.1-py3-none-any.whl", "jaxlib-0.12.1-cp312-cp312-manylinux.whl", "jax_cuda12_plugin-0.12.1-py3-none-any.whl"] { fs::write(root.join(name), "wheel").unwrap(); }
    let versions = parse_wheel_metadata::parse_expected_wheel_versions(&root).unwrap();
    assert_eq!(versions.get("jax"), Some(&"0.12.1".to_owned()));
    assert_eq!(parse_wheel_metadata::render(&parse_wheel_metadata::Options { wheel_dir: root.clone(), pretty: false }).unwrap(), r#"{"jax":"0.12.1","jax-cuda12-plugin":"0.12.1","jaxlib":"0.12.1"}"#);
    fs::write(root.join("jax--py3-none-any.whl"), "wheel").unwrap();
    assert!(parse_wheel_metadata::parse_expected_wheel_versions(&root).is_err());

    let metadata = setup::setup_metadata("0.12.1", "0.12.1", false);
    assert_eq!(metadata.name, "jax");
    assert_eq!(metadata.minimum_jaxlib_version, "0.12.1");
    assert_eq!(metadata.extras_require.len(), 16 + 2 * setup::GFX_TARGETS.len());
    assert!(metadata.extras_require.contains_key("rocm10-device-gfx1250"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn xdist_and_junit_contracts_preserve_source_order() {
    let mut env = BTreeMap::from([(String::from("ROCR_VISIBLE_DEVICES"), String::from("2, 5"))]);
    let settings = conftest::XdistSettings { rocm_devices: Some(2), ..Default::default() };
    assert!(conftest::collection_environment(&mut env, "gw1", &settings));
    assert_eq!(env.get("ROCR_VISIBLE_DEVICES"), Some(&String::from("5")));
    assert_eq!(env.get("HIP_VISIBLE_DEVICES"), Some(&String::from("0")));
    assert!(!conftest::collection_environment(&mut env, "master", &settings));

    let properties = conftest::junit_properties(&conftest::ItemMetadata { file: Some(String::from("tests\\x.py")), line: Some(4), original_name: None, item_name: String::from("test_case3"), function_name: Some(String::from("test_case3")), wrapped_name: Some(String::from("test_case")) });
    assert_eq!(properties.get("file"), Some(&String::from("tests/x.py")));
    assert_eq!(properties.get("line"), Some(&String::from("5")));
    assert_eq!(properties.get("base_test_name"), Some(&String::from("test_case")));
}
