//! Rust contract for `jax/.github/workflows/scripts/select_continuous_wheel_test_jobs.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::OpenOptions;
use std::io::Write;

#[derive(Clone, Copy, Debug)]
pub struct JobSpec {
    pub job_id: &'static str,
    pub platform: &'static str,
    pub suite: &'static str,
    pub requires_builds: &'static [&'static str],
}

pub const BUILD_JOBS: &[&str] = &[
    "build_jax_artifact",
    "build_jaxlib_artifact",
    "build_cuda_artifacts",
    "build_rocm_artifacts",
];

pub const JOB_SPECS: &[JobSpec] = &[
    JobSpec { job_id: "run_pytest_cpu", platform: "cpu", suite: "pytest", requires_builds: &["build_jax_artifact", "build_jaxlib_artifact"] },
    JobSpec { job_id: "run_pytest_cuda", platform: "cuda", suite: "pytest", requires_builds: &["build_jax_artifact", "build_jaxlib_artifact", "build_cuda_artifacts"] },
    JobSpec { job_id: "run_bazel_test_cpu_py_import", platform: "cpu", suite: "bazel", requires_builds: &[] },
    JobSpec { job_id: "run_bazel_test_cuda", platform: "cuda", suite: "bazel", requires_builds: &["build_jax_artifact", "build_jaxlib_artifact", "build_cuda_artifacts"] },
    JobSpec { job_id: "run_bazel_test_cuda_py_import", platform: "cuda", suite: "bazel", requires_builds: &[] },
    JobSpec { job_id: "run_pytest_tpu", platform: "tpu", suite: "pytest", requires_builds: &["build_jax_artifact", "build_jaxlib_artifact"] },
    JobSpec { job_id: "run_bazel_test_tpu", platform: "tpu", suite: "bazel", requires_builds: &[] },
    JobSpec { job_id: "run_pytest_rocm", platform: "rocm", suite: "pytest", requires_builds: &["build_jax_artifact", "build_jaxlib_artifact", "build_rocm_artifacts"] },
    JobSpec { job_id: "run_bazel_test_rocm", platform: "rocm", suite: "bazel", requires_builds: &["build_jax_artifact", "build_jaxlib_artifact", "build_rocm_artifacts"] },
    JobSpec { job_id: "run_bazel_test_rocm_pypi", platform: "rocm", suite: "bazel", requires_builds: &[] },
];

pub const VALID_XLA_TRACKS: &[&str] = &["pinned", "head", "commit"];
pub const ROCM_PLATFORM: &str = "rocm";
pub const ALL_NON_ROCM_PLATFORMS: &str = "all-non-rocm";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionInput {
    pub platforms: String,
    pub suites: String,
    pub xla_track: String,
    pub xla_commit: String,
    pub halt_for_connection: String,
    pub run_build_bazel: String,
    pub run_pytest: String,
}

impl Default for SelectionInput {
    fn default() -> Self {
        Self {
            platforms: "all".into(),
            suites: "all".into(),
            xla_track: "pinned".into(),
            xla_commit: String::new(),
            halt_for_connection: "none".into(),
            run_build_bazel: "true".into(),
            run_pytest: "true".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub selected_jobs: BTreeMap<String, bool>,
    pub required_builds: BTreeMap<String, bool>,
    pub halt_for_connection_jobs: BTreeMap<String, String>,
    pub clone_main_xla: String,
    pub xla_commit: String,
}

fn normalize_csv(value: &str) -> String {
    value.chars().filter(|ch| !ch.is_whitespace()).flat_map(char::to_lowercase).collect()
}

fn all_job_ids() -> BTreeSet<String> {
    BUILD_JOBS
        .iter()
        .chain(JOB_SPECS.iter().map(|job| &job.job_id))
        .map(|id| (*id).to_owned())
        .collect()
}

fn parse_selection(name: &str, value: &str, allowed: &BTreeSet<String>) -> Result<BTreeSet<String>, String> {
    let value = normalize_csv(if value.is_empty() { "all" } else { value });
    if value.is_empty() || value == "all" {
        return Ok(allowed.clone());
    }
    let mut selected = BTreeSet::new();
    for token in value.split(',') {
        if token.is_empty() {
            return Err(format!("{name} contains an empty value."));
        }
        if !allowed.contains(token) {
            return Err(format!("Invalid {name} value: {token}"));
        }
        selected.insert(token.to_owned());
    }
    Ok(selected)
}

fn parse_platforms(value: &str, allowed: &BTreeSet<String>) -> Result<BTreeSet<String>, String> {
    let value = normalize_csv(if value.is_empty() { "all" } else { value });
    if value == ALL_NON_ROCM_PLATFORMS {
        return Ok(allowed.iter().filter(|platform| platform.as_str() != ROCM_PLATFORM).cloned().collect());
    }
    parse_selection("platforms", &value, allowed)
}

fn parse_halt_for_connection(value: &str, allowed: &BTreeSet<String>) -> Result<BTreeSet<String>, String> {
    let value = normalize_csv(if value.is_empty() { "none" } else { value });
    if value.is_empty() || value == "none" {
        return Ok(BTreeSet::new());
    }
    let mut selected = BTreeSet::new();
    for token in value.split(',') {
        if token.is_empty() {
            return Err("halt-for-connection contains an empty value.".into());
        }
        let canonical = token.replace('-', "_");
        if !allowed.contains(&canonical) {
            return Err(format!("Invalid halt-for-connection value: {token}"));
        }
        selected.insert(canonical);
    }
    Ok(selected)
}

fn parse_bool(name: &str, value: &str) -> Result<bool, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!("Invalid {name} value: {value}")),
    }
}

pub fn selected_xla_values(xla_track: &str, xla_commit: &str) -> (String, String) {
    match xla_track {
        "pinned" => ("0".into(), String::new()),
        "commit" => ("1".into(), xla_commit.into()),
        _ => ("1".into(), String::new()),
    }
}

pub fn select(input: &SelectionInput) -> Result<Selection, String> {
    let allowed_platforms: BTreeSet<String> = JOB_SPECS.iter().map(|job| job.platform.into()).collect();
    let allowed_suites: BTreeSet<String> = JOB_SPECS.iter().map(|job| job.suite.into()).collect();
    let all_ids = all_job_ids();
    let platforms = parse_platforms(&input.platforms, &allowed_platforms)?;
    let suites = parse_selection("suites", &input.suites, &allowed_suites)?;
    let xla_track = input.xla_track.trim().to_ascii_lowercase();
    let xla_commit = input.xla_commit.trim().to_ascii_lowercase();
    let halt = parse_halt_for_connection(&input.halt_for_connection, &all_ids)?;
    let run_build_bazel = parse_bool("run-build-bazel", &input.run_build_bazel)?;
    let run_pytest = parse_bool("run-pytest", &input.run_pytest)?;

    if !VALID_XLA_TRACKS.contains(&xla_track.as_str()) {
        return Err(format!("Invalid xla_track value: {xla_track}"));
    }
    if xla_track == "commit" && xla_commit.is_empty() {
        return Err("xla_commit must be set when xla_track is \"commit\".".into());
    }
    if xla_track != "commit" && !xla_commit.is_empty() {
        return Err("xla_commit must only be set when xla_track is \"commit\".".into());
    }
    if xla_track == "commit"
        && (xla_commit.len() != 40 || !xla_commit.chars().all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase()))
    {
        return Err("xla_commit must be a full 40-character hexadecimal commit SHA.".into());
    }
    if xla_track != "pinned" && platforms.contains(ROCM_PLATFORM) {
        return Err("ROCm jobs do not support custom XLA selection. Use xla_track=\"pinned\" or exclude ROCm from platforms.".into());
    }

    let mut selected_jobs: BTreeMap<String, bool> = BTreeMap::new();
    let mut required_builds: BTreeMap<String, bool> = BUILD_JOBS.iter().map(|build| ((*build).into(), false)).collect();
    for job in JOB_SPECS {
        let suite_allowed = if job.suite == "pytest" { run_pytest } else { run_build_bazel };
        let selected = platforms.contains(job.platform) && suites.contains(job.suite) && suite_allowed;
        selected_jobs.insert(job.job_id.into(), selected);
        if selected {
            for build in job.requires_builds {
                required_builds.insert((*build).into(), true);
            }
        }
    }
    let mut active_jobs: BTreeSet<String> = selected_jobs.iter().filter(|(_, selected)| **selected).map(|(id, _)| id.clone()).collect();
    active_jobs.extend(required_builds.iter().filter(|(_, required)| **required).map(|(build, _)| build.clone()));
    let inactive: Vec<_> = halt.difference(&active_jobs).cloned().collect();
    if !inactive.is_empty() {
        return Err(format!("halt-for-connection targets are not selected or required: {}", inactive.join(",")));
    }
    let rocm_jobs: BTreeSet<&str> = ["build_rocm_artifacts", "run_pytest_rocm", "run_bazel_test_rocm", "run_bazel_test_rocm_pypi"].into_iter().collect();
    let halt_for_connection_jobs = all_ids.into_iter().map(|id| {
        let value = if halt.contains(&id) && !rocm_jobs.contains(id.as_str()) { "yes" } else { "no" };
        (id, value.into())
    }).collect();
    let (clone_main_xla, selected_xla_commit) = selected_xla_values(&xla_track, &xla_commit);
    Ok(Selection { selected_jobs, required_builds, halt_for_connection_jobs, clone_main_xla, xla_commit: selected_xla_commit })
}

fn emit(name: &str, value: &str) -> Result<(), String> {
    let line = format!("{name}={value}\n");
    if let Ok(path) = env::var("GITHUB_OUTPUT") {
        OpenOptions::new().create(true).append(true).open(path).and_then(|mut file| file.write_all(line.as_bytes())).map_err(|error| error.to_string())
    } else {
        print!("{line}");
        Ok(())
    }
}

fn write_summary(input: &SelectionInput, selection: &Selection) -> Result<(), String> {
    let Ok(path) = env::var("GITHUB_STEP_SUMMARY") else { return Ok(()) };
    let selected = selection.selected_jobs.iter().filter(|(_, value)| **value).map(|(id, _)| format!("- `{id}`")).collect::<Vec<_>>().join("\n");
    let builds = selection.required_builds.iter().filter(|(_, value)| **value).map(|(id, _)| format!("- `{id}`")).collect::<Vec<_>>().join("\n");
    let text = format!("### Wheel test selection\n\n| Setting | Value |\n| --- | --- |\n| platforms | `{}` |\n| suites | `{}` |\n| xla_track | `{}` |\n| xla_commit | `{}` |\n| run-build-bazel | `{}` |\n| run-pytest | `{}` |\n\n### Selected jobs\n\n{}\n\n### Required artifact builds\n\n{}\n", input.platforms, input.suites, input.xla_track, if selection.xla_commit.is_empty() { "none" } else { &selection.xla_commit }, input.run_build_bazel, input.run_pytest, if selected.is_empty() { "None" } else { &selected }, if builds.is_empty() { "None" } else { &builds });
    OpenOptions::new().create(true).append(true).open(path).and_then(|mut file| file.write_all(text.as_bytes())).map_err(|error| error.to_string())
}

fn main() {
    let mut input = SelectionInput::default();
    input.platforms = env::var("INPUT_PLATFORMS").unwrap_or(input.platforms);
    input.suites = env::var("INPUT_SUITES").unwrap_or(input.suites);
    input.xla_track = env::var("INPUT_XLA_TRACK").unwrap_or(input.xla_track);
    input.xla_commit = env::var("INPUT_XLA_COMMIT").unwrap_or_default();
    input.halt_for_connection = env::var("INPUT_HALT_FOR_CONNECTION").unwrap_or(input.halt_for_connection);
    input.run_build_bazel = env::var("INPUT_RUN_BUILD_BAZEL").unwrap_or(input.run_build_bazel);
    input.run_pytest = env::var("INPUT_RUN_PYTEST").unwrap_or(input.run_pytest);
    let result = select(&input).and_then(|selection| {
        emit("selected_jobs", &serde_json::to_string(&selection.selected_jobs).map_err(|error| error.to_string())?)?;
        emit("required_builds", &serde_json::to_string(&selection.required_builds).map_err(|error| error.to_string())?)?;
        emit("halt_for_connection_jobs", &serde_json::to_string(&selection.halt_for_connection_jobs).map_err(|error| error.to_string())?)?;
        emit("clone_main_xla", &selection.clone_main_xla)?;
        emit("xla_commit", &selection.xla_commit)?;
        write_summary(&input, &selection)
    });
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
