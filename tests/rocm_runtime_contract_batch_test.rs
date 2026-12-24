#[path = "../build/rocm/dev_build_rocm.rs"]
#[allow(dead_code)]
mod dev_build_rocm;
#[path = "../build/rocm/run_single_gpu.rs"]
#[allow(dead_code)]
mod run_single_gpu;

#[test]
fn dev_build_preserves_rocm_discovery_and_command_contracts() {
    assert_eq!(dev_build_rocm::parse_rocm_version("6.1.1-42\n"), Some("6.1.1".into()));
    assert_eq!(dev_build_rocm::parse_rocm_target("GPU gfx942\n"), Some("gfx942".into()));
    let config = dev_build_rocm::parse_args(["--use-clang=true", "--xla-path=/src/xla"].into_iter().map(str::to_owned)).unwrap();
    let command = dev_build_rocm::build_command(&config, "6.1.1", "gfx942");
    assert!(command.iter().any(|arg| arg == "--use_clang=true"));
    assert!(command.iter().any(|arg| arg.contains("override_repository=xla=/src/xla")));
    assert_eq!(dev_build_rocm::uninstall_command(&["jax", "jaxlib"])[0], "uv");
}

#[test]
fn report_runner_keeps_json_csv_and_gpu_environment_contracts() {
    let root = std::env::temp_dir().join(format!("rust_jax_gpu_reports_{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("one_log.json"), r#"{"nodeid":"tests/a.py::test_a"}"#).unwrap();
    std::fs::write(root.join("one_log.csv"), "id,status\n1,ok\n").unwrap();
    let log = root.join("collect_module_log.jsonl");
    std::fs::write(&log, r#"{"nodeid":"tests/a.py::test_a"}
{"nodeid":"tests/b.py::test_b"}
{"nodeid":"tests/a.py::test_c"}
"#).unwrap();
    assert_eq!(run_single_gpu::parse_test_log(&log).unwrap().len(), 2);
    assert_eq!(run_single_gpu::combine_json_reports(&root).unwrap(), 1);
    assert_eq!(run_single_gpu::combine_csv_reports(&root).unwrap(), 1);
    let plan = run_single_gpu::test_plan(std::path::Path::new("tests/a.py"), 2, false, &root);
    assert_eq!(plan.environment.get("HIP_VISIBLE_DEVICES").map(String::as_str), Some("2"));
    assert!(plan.command.iter().any(|value| value == "-x"));
    assert_eq!(run_single_gpu::find_num_gpus("00:00 controller AMD/ATI\n00:01 accel AMD/ATI\n"), 2);
    let _ = std::fs::remove_dir_all(root);
}
