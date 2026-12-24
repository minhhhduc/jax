#[path = "../build/build.rs"]
#[allow(dead_code)]
mod build;
#[path = "../build/check_copyright.rs"]
#[allow(dead_code)]
mod check_copyright;
#[path = "../build/portserver.rs"]
#[allow(dead_code)]
mod portserver;
#[path = "../build/update_requirements_uv.rs"]
#[allow(dead_code)]
mod update_requirements_uv;

#[test]
fn build_cli_parses_and_constructs_bazel_contract() {
    let args = build::BuildArgs::parse_from([
        "build", "--bazel_path", "bazel", "--wheels=jaxlib", "--bazel_options=--define=ML_WHEEL_TYPE=nightly",
        "--target_cpu_features", "default", "--python_version=3.15-ft",
    ].into_iter().map(str::to_owned)).unwrap();
    assert_eq!(args.python_version, "3.15-ft");
    let plan = build::build_plan(&args, &build::BuildPlatform { arch: "x86_64".into(), os_name: "linux".into() }).unwrap();
    assert!(plan.wheel_commands[0].contains("//jaxlib/tools:jaxlib_wheel"));
    assert!(plan.configure_options.contains("--repo_env=HERMETIC_PYTHON_VERSION=3.15"));

    let target = build::BuildArgs::parse_from(["build", "--bazel_options=--cpu=aarch64"].into_iter().map(str::to_owned)).unwrap();
    let plan = build::build_plan(&target, &build::BuildPlatform { arch: "x86_64".into(), os_name: "linux".into() }).unwrap();
    assert_eq!(plan.target_cpu, "aarch64");
}

#[test]
fn copyright_checker_reads_the_source_header() {
    let path = std::env::temp_dir().join(format!("rust_jax_copyright_{}", std::process::id()));
    std::fs::write(&path, "Copyright 2026 The JAX Authors\nLicensed under the Apache License, Version 2.0").unwrap();
    assert!(check_copyright::check_copyright(&path).unwrap());
    std::fs::write(&path, "missing").unwrap();
    assert!(!check_copyright::check_copyright(&path).unwrap());
    std::fs::write(&path, "Copyright 12345 The JAX Authors\nLicensed under the Apache License, Version 2.0").unwrap();
    assert!(!check_copyright::check_copyright(&path).unwrap());
    let _ = std::fs::remove_file(path);
}

#[test]
fn portserver_preserves_range_and_request_contracts() {
    let ports = portserver::parse_port_ranges("15000-15002,16000-16001,invalid,70000-70001,70000-10");
    assert_eq!(ports.len(), 5);
    assert!(ports.contains(&15001));
    let mut handler = portserver::PortServerRequestHandler::new(ports).unwrap();
    assert!(handler.handle_port_request(b"0\n").is_empty());
    assert_eq!(handler.stats.denied_allocations, 1);
    assert_eq!(portserver::parse_command_line(vec!["--portserver_static_pool=15000-15001".into()]).unwrap().portserver_static_pool, "15000-15001");
    assert_eq!(portserver::parse_command_line(vec!["--portserver_unix_socket_address=@alias".into()]).unwrap().portserver_address, "@alias");
}

#[test]
fn requirements_update_builds_uv_command_and_supports_dry_run() {
    let root = std::env::temp_dir().join(format!("rust_jax_requirements_{}", std::process::id()));
    std::fs::create_dir_all(root.join("build")).unwrap();
    for source in update_requirements_uv::COMMON_SRCS { std::fs::write(root.join(source), "input").unwrap(); }
    let options = update_requirements_uv::UpdateOptions { upgrade: false, upgrade_package: vec!["numpy".into()], dry_run: true, ..Default::default() };
    let command = update_requirements_uv::build_uv_command("3.15", &options).unwrap().get_command_as_string();
    assert!(command.contains("--upgrade-package numpy"));
    let result = update_requirements_uv::update_requirements(&root, "3.15", &options, &update_requirements_uv::command::SubprocessExecutor::default()).unwrap();
    assert_eq!(result.return_code, 0);
    assert!(update_requirements_uv::UpdateOptions::default().upgrade);
    let _ = std::fs::remove_dir_all(root);
}
