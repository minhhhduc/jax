use std::path::PathBuf;

use jaxlib::tools::{
    build_gpu_kernels_wheel::{prepare_wheel_cuda, GpuKernelWheelOptions},
    build_gpu_plugin_wheel::{prepare_plugin_wheel, GpuPluginWheelOptions},
    build_mosaic_wheel::MosaicWheelOptions,
    build_utils::{self, WheelMode},
    build_wheel::{
        get_file_path, patch_copy_mlir_import, prepare_wheel, write_setup_cfg, JaxlibWheelOptions,
    },
    wheel_size_test::{verify_wheel_size, WheelSizeError},
};

#[test]
fn source_map_and_platform_contracts_match() {
    let map = build_utils::create_wheel_sources_map(
        &[
            "jaxlib/version.py",
            "external/xla/xla/ffi/api/c_api.h",
            "bazel-out/k8-opt/bin/jaxlib/mlir/ext.py",
        ],
        &["jaxlib"],
    )
    .unwrap();
    assert_eq!(map.get("jaxlib/version.py"), Some(&"jaxlib/version.py".to_owned()));
    assert_eq!(
        map.get("xla/ffi/api/c_api.h"),
        Some(&"external/xla/xla/ffi/api/c_api.h".to_owned())
    );
    assert_eq!(
        map.get("jaxlib/mlir/ext.py"),
        Some(&"bazel-out/k8-opt/bin/jaxlib/mlir/ext.py".to_owned())
    );
    assert_eq!(build_utils::get_source_file_prefix(&[]), "__main__/");
    assert_eq!(
        build_utils::platform_tag_for("Linux", "x86_64", "oneapi").unwrap(),
        "manylinux_2_31_x86_64"
    );
    assert_eq!(
        build_utils::platform_tag_for("Windows", "AMD64", "none").unwrap(),
        "win_amd64"
    );
}

#[test]
fn wheel_build_plans_validate_source_arguments() {
    let kernel = GpuKernelWheelOptions {
        output_path: "out".into(),
        jaxlib_git_hash: "abc".into(),
        cpu: "x86_64".into(),
        platform_version: "12".into(),
        editable: false,
        enable_cuda: true,
        enable_rocm: false,
        enable_oneapi: false,
        srcs: vec!["jaxlib/version.py".into()],
        nvidia_wheel_versions_data: Some("versions".into()),
    };
    assert_eq!(
        prepare_wheel_cuda(&kernel).unwrap().package_name,
        "jax cuda12 plugin"
    );
    assert_eq!(prepare_wheel_cuda(&kernel).unwrap().mode, WheelMode::Wheel);

    let plugin = GpuPluginWheelOptions {
        sources_path: None,
        output_path: "out".into(),
        jaxlib_git_hash: String::new(),
        cpu: "x86_64".into(),
        platform_version: "12".into(),
        editable: true,
        enable_cuda: false,
        enable_rocm: true,
        enable_oneapi: false,
        srcs: vec![],
        nvidia_wheel_versions_data: None,
    };
    assert_eq!(
        prepare_plugin_wheel(&plugin).unwrap().package_name,
        "jax rocm plugin"
    );
    assert_eq!(
        prepare_plugin_wheel(&plugin).unwrap().mode,
        WheelMode::Editable
    );

    let mosaic = MosaicWheelOptions {
        sources_path: None,
        output_path: "out".into(),
        jaxlib_git_hash: String::new(),
        cpu: "x86_64".into(),
        platform_version: "12".into(),
        editable: false,
        srcs: vec![],
        nvidia_wheel_versions_data: "versions".into(),
    };
    assert!(mosaic.validate().is_ok());

    let jaxlib = JaxlibWheelOptions {
        sources_path: None,
        output_path: "out".into(),
        jaxlib_git_hash: "abc".into(),
        cpu: "x86_64".into(),
        editable: false,
        srcs: vec![],
    };
    assert_eq!(prepare_wheel(&jaxlib).unwrap().package_name, "jaxlib");
}

#[test]
fn wheel_size_contract_uses_python_mib_floor_and_error() {
    let path = PathBuf::from(std::env::temp_dir()).join("rust-jax-wheel-size-test.whl");
    std::fs::write(&path, vec![0_u8; 1 << 20]).unwrap();
    assert_eq!(verify_wheel_size(&path, 1).unwrap(), 1);
    let error = verify_wheel_size(&path, 0).unwrap_err();
    assert!(matches!(
        error,
        WheelSizeError::TooLarge {
            size_mib: 1,
            max_size_mib: 0,
            ..
        }
    ));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn build_file_and_setup_contracts_preserve_source_operations() {
    let root = std::env::temp_dir().join(format!("rust-jax-tools-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source.py");
    std::fs::write(
        &source,
        "cuda_version = 0  # placeholder\nrocm_version = 0  # placeholder\nfrom mlir import ir\n",
    )
    .unwrap();
    let map = std::collections::BTreeMap::from([(
        "source.py".to_owned(),
        source.to_string_lossy().into_owned(),
    )]);
    let copied = build_utils::copy_file(&["source.py"], &root.join("copied"), None, Some(&map))
        .unwrap();
    assert_eq!(copied[0].file_name().unwrap(), "source.py");
    let setup = root.join("setup");
    std::fs::create_dir_all(&setup).unwrap();
    std::fs::copy(&source, setup.join("setup.py")).unwrap();
    build_utils::update_setup_with_cuda_and_nvidia_wheel_versions(&setup, "12", "versions")
        .unwrap();
    build_utils::update_setup_with_rocm_version(&setup, "6.2").unwrap();
    let updated = std::fs::read_to_string(setup.join("setup.py")).unwrap();
    assert!(updated.contains("cuda_version = 12"));
    assert!(updated.contains("rocm_version = 6.2"));

    let patched = patch_copy_mlir_import("source.py", &root.join("patched"), Some(&map)).unwrap();
    assert!(std::fs::read_to_string(patched)
        .unwrap()
        .contains("from jaxlib.mlir import ir"));
    assert_eq!(get_file_path("source.py", Some(&map)).unwrap(), source);
    assert!(write_setup_cfg(&root.join("cfg"), "x86_64").unwrap().exists());
    std::fs::remove_dir_all(root).unwrap();
}
