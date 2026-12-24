#[path = "../ci/select_continuous_wheel_test_jobs.rs"]
#[allow(dead_code)]
mod selector;

#[test]
fn selector_defaults_select_all_jobs_and_artifacts() {
    let selection = selector::select(&selector::SelectionInput::default()).unwrap();
    assert_eq!(selection.selected_jobs.values().filter(|value| **value).count(), selector::JOB_SPECS.len());
    assert!(selection.required_builds.values().all(|required| *required));
    assert_eq!(selection.clone_main_xla, "0");
}

#[test]
fn selector_excludes_rocm_and_tracks_custom_xla() {
    let input = selector::SelectionInput {
        platforms: "all-non-rocm".into(),
        suites: "pytest".into(),
        xla_track: "head".into(),
        run_build_bazel: "false".into(),
        ..Default::default()
    };
    let selection = selector::select(&input).unwrap();
    assert!(selection.selected_jobs["run_pytest_cpu"]);
    assert!(!selection.selected_jobs["run_bazel_test_cpu_py_import"]);
    assert!(!selection.selected_jobs["run_pytest_rocm"]);
    assert_eq!(selection.clone_main_xla, "1");
    assert!(selection.xla_commit.is_empty());
}

#[test]
fn selector_rejects_invalid_commit_and_inactive_halt_job() {
    let invalid_commit = selector::SelectionInput {
        xla_track: "commit".into(),
        xla_commit: "deadbeef".into(),
        ..Default::default()
    };
    assert!(selector::select(&invalid_commit).unwrap_err().contains("40-character"));

    let inactive_halt = selector::SelectionInput {
        platforms: "cpu".into(),
        halt_for_connection: "run_pytest_cuda".into(),
        ..Default::default()
    };
    assert!(selector::select(&inactive_halt).unwrap_err().contains("not selected or required"));
}
