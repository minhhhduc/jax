use std::path::PathBuf;

use jaxlib::tools::{
    build_gpu_kernels_wheel::{prepare_wheel_cuda, GpuKernelWheelOptions},
    build_gpu_plugin_wheel::{prepare_plugin_wheel, GpuPluginWheelOptions},
    build_mosaic_wheel::MosaicWheelOptions,
    build_utils::{self, WheelMode},
    build_wheel::{prepare_wheel, JaxlibWheelOptions},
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
