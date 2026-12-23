#![allow(dead_code)]

#[path = "../build/rocm/tools/build_wheels.rs"]
mod build_wheels;
#[path = "../build/rocm/tools/fixwheel.rs"]
mod fixwheel;
#[path = "../build/rocm/tools/get_rocm.rs"]
mod get_rocm;
#[path = "../build/rocm/tools/libc.rs"]
mod libc_tool;
#[path = "../build/rocm/tools/symbols.rs"]
mod symbols;

#[test]
fn rocm_wheel_plans_preserve_versions_and_output_contracts() {
    assert_eq!(build_wheels::to_cpy_ver("3.15").unwrap(), "cp315");
    assert!(build_wheels::to_cpy_ver("bad").is_err());
    assert_eq!(build_wheels::scan_for_wheels("Output wheel: jaxlib.whl\n", "stderr").unwrap(), vec!["jaxlib.whl".to_owned()]);
    assert_eq!(build_wheels::scan_for_wheels("Successfully built jax-src and jax-0.12.1-py3-none-any.whl\n", "stdout").unwrap(), vec!["jax-0.12.1-py3-none-any.whl".to_owned()]);
    let args = build_wheels::BuildArgs::parse_from(["--compiler=clang", "D:/jax"].into_iter().map(str::to_owned)).unwrap();
    assert_eq!(args.compiler, "clang");
    assert_eq!(args.jax_path, std::path::PathBuf::from("D:/jax"));
}

#[test]
fn wheel_fixer_builds_auditwheel_repair_descriptor() {
    let path = std::path::Path::new("jaxlib-0.12.1-cp315-cp315-manylinux2014_x86_64.whl");
    let name = fixwheel::parse_wheel_name(path).unwrap();
    assert_eq!(name.platform_tag, "manylinux2014_x86_64");
    assert_eq!(fixwheel::normalized_platform(path).unwrap(), "linux_x86_64");
    let plan = fixwheel::repair_plan(path, ["libamdhip64.so".into()]).unwrap();
    assert!(plan.command.windows(2).any(|pair| pair[0] == "--exclude" && pair[1] == "libamdhip64.so"));
}

#[test]
fn rocm_install_metadata_and_repository_contracts_are_deterministic() {
    let version = get_rocm::parse_version("6.1.0").unwrap();
    assert_eq!(version, get_rocm::Version { major: 6, minor: 1, rev: Some(0) });
    let metadata = get_rocm::parse_os_release("ID=ubuntu\nVERSION_ID=24.04\nVERSION_CODENAME=noble\n");
    assert_eq!(get_rocm::get_system(&metadata).unwrap().package_manager, "apt");
    let (_, package) = get_rocm::build_installer_url("6.1.1", &metadata).unwrap();
    assert_eq!(package, "amdgpu-install-internal_6.1-24.04-1_all.deb");
    let files = get_rocm::setup_repos_ubuntu("6.1.0", &metadata).unwrap();
    assert!(files[1].content.contains("rocm/apt/6.1 noble"));
    assert_eq!(get_rocm::parse_latest_tag("rocm-6.1.1"), Some("6.1.1"));
}

#[test]
fn libc_and_symbol_tools_keep_their_platform_neutral_contracts() {
    let _ = libc_tool::get_libc_version();
    assert_eq!(symbols::parse("2.28").unwrap(), (2, 28));
    assert_eq!(symbols::highest_for_text("x (GLIBC_2.17)\ny (GLIBC_2.28)\n"), Some((2, 28)));
    assert_eq!(symbols::highest_for_text("no versions"), None);
}

#[test]
fn wheel_discovery_lists_only_wheel_files() {
    let root = std::env::temp_dir().join(format!("rust_jax_rocm_{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("jaxlib.whl"), "wheel").unwrap();
    std::fs::write(root.join("README"), "not a wheel").unwrap();
    assert_eq!(build_wheels::find_wheels(&root).unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(root);
}
