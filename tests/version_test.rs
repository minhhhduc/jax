use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[path = "../src/version.rs"]
#[allow(dead_code)]
mod version;

use version::{
    _get_version_for_build_with, _get_version_string_with, _is_prerelease_with, _version_as_tuple,
    BuildError, Environment, GitProvider, LocalDateProvider, VersionContext, VersionError,
    run_build_py, run_sdist, write_version_file,
};

#[test]
fn default_runtime_metadata_uses_the_rust_native_provider_path() {
    assert_eq!(version::VERSION, "0.12.1");
    assert_eq!(version::MINIMUM_JAXLIB_VERSION, "0.12.1");
    assert_eq!(version::RELEASE_VERSION, None);
    assert_eq!(version::GIT_HASH, None);
    assert!(!version::_get_version_string().is_empty());
    assert!(!version::_get_version_for_build().is_empty());
    let _ = version::_is_prerelease();
}

#[derive(Default)]
struct TestEnvironment {
    values: HashMap<String, String>,
}

impl TestEnvironment {
    fn with(values: &[(&str, &str)]) -> Self {
        Self {
            values: values
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect(),
        }
    }
}

impl Environment for TestEnvironment {
    fn get(&self, key: &str) -> Option<String> {
        self.values.get(key).cloned()
    }
}

struct TestDateProvider {
    today: String,
    timestamps: HashMap<i64, String>,
}

impl LocalDateProvider for TestDateProvider {
    fn today_yyyymmdd(&self) -> String {
        self.today.clone()
    }

    fn date_for_unix_timestamp(&self, timestamp: i64) -> Option<String> {
        self.timestamps.get(&timestamp).cloned()
    }
}

struct TestGitProvider {
    output: Option<String>,
    calls: Arc<Mutex<usize>>,
}

impl GitProvider for TestGitProvider {
    fn show_head(&self, _working_directory: &Path) -> Result<String, VersionError> {
        *self.calls.lock().expect("git call lock poisoned") += 1;
        self.output.clone().ok_or(VersionError::GitUnavailable)
    }
}

fn context<'a>(
    base_version: &'a str,
    release_version: Option<&'a str>,
    environment: &'a TestEnvironment,
    git: &'a TestGitProvider,
    date: &'a TestDateProvider,
) -> VersionContext<'a> {
    VersionContext {
        base_version,
        release_version,
        source_directory: Path::new("/source/jax"),
        environment,
        git,
        date,
    }
}

fn date_provider() -> TestDateProvider {
    TestDateProvider {
        today: "20261210".to_owned(),
        timestamps: [(1_731_433_958, "20241112".to_owned())]
            .into_iter()
            .collect(),
    }
}

fn git_provider(output: Option<&str>, calls: &Arc<Mutex<usize>>) -> TestGitProvider {
    TestGitProvider {
        output: output.map(str::to_owned),
        calls: Arc::clone(calls),
    }
}

#[test]
fn version_selection_prioritizes_release_and_wheel_metadata_without_git() {
    let calls = Arc::new(Mutex::new(0));
    let environment = TestEnvironment::with(&[("WHEEL_VERSION_SUFFIX", ".dev7")]);
    let git = git_provider(Some("1731433958-abc123"), &calls);
    let date = date_provider();
    let first_context = context("1.2.3", Some("1.2.3.dev4567"), &environment, &git, &date);

    assert_eq!(_get_version_string_with(&first_context), "1.2.3.dev4567");
    assert_eq!(_get_version_for_build_with(&first_context), "1.2.3.dev4567");
    assert_eq!(*calls.lock().expect("git call lock poisoned"), 0);

    let second_context = context("1.2.3", None, &environment, &git, &date);
    assert_eq!(_get_version_string_with(&second_context), "1.2.3.dev7");
    assert_eq!(_get_version_for_build_with(&second_context), "1.2.3.dev7");
    assert_eq!(*calls.lock().expect("git call lock poisoned"), 0);
}

#[test]
fn build_version_environment_priority_matches_upstream() {
    let calls = Arc::new(Mutex::new(0));
    let git = git_provider(Some("1731433958-abc123"), &calls);
    let date = date_provider();

    let release = TestEnvironment::with(&[("JAX_RELEASE", "1")]);
    assert_eq!(
        _get_version_for_build_with(&context("1.2.3", None, &release, &git, &date)),
        "1.2.3"
    );

    let nightly = TestEnvironment::with(&[("JAX_NIGHTLY", "1")]);
    assert_eq!(
        _get_version_for_build_with(&context("1.2.3", None, &nightly, &git, &date)),
        "1.2.3.dev20261210"
    );

    let custom = TestEnvironment::with(&[("JAX_CUSTOM_VERSION_SUFFIX", "test")]);
    assert_eq!(
        _get_version_for_build_with(&context("1.2.3", None, &custom, &git, &date)),
        "1.2.3.dev20241112+abc123.test"
    );

    let prerelease = TestEnvironment::with(&[("WHEEL_VERSION_SUFFIX", "rc0")]);
    assert_eq!(
        _get_version_for_build_with(&context("1.2.3", None, &prerelease, &git, &date)),
        "1.2.3rc0"
    );
    assert!(_is_prerelease_with(&prerelease));
}

#[test]
fn git_failure_falls_back_to_local_today_and_git_success_uses_local_commit_date() {
    let calls = Arc::new(Mutex::new(0));
    let environment = TestEnvironment::default();
    let date = date_provider();

    let failed_git = git_provider(None, &calls);
    let failed = context("1.2.3", None, &environment, &failed_git, &date);
    assert_eq!(_get_version_string_with(&failed), "1.2.3.dev20261210");

    let successful_git = git_provider(Some("1731433958-abc123"), &calls);
    let successful = context("1.2.3", None, &environment, &successful_git, &date);
    assert_eq!(
        _get_version_string_with(&successful),
        "1.2.3.dev20241112+abc123"
    );
}

#[test]
fn version_tuple_preserves_large_and_unicode_decimal_components() {
    assert_eq!(
        _version_as_tuple("123456789012345678901234567890.１２.٣").unwrap(),
        vec![
            version::BigInt::parse_bytes(b"123456789012345678901234567890", 10).unwrap(),
            version::BigInt::from(12_u8),
            version::BigInt::from(3_u8),
        ]
    );
    assert_eq!(
        _version_as_tuple("1.2rc1").unwrap(),
        vec![version::BigInt::from(1_u8)]
    );
    assert!(matches!(
        _version_as_tuple("1.²"),
        Err(VersionError::InvalidVersionComponent(_))
    ));
}

fn unique_fixture_path(name: &str) -> PathBuf {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "rust_jax_version_{name}_{}_{}",
        std::process::id(),
        timestamp
    ))
}

fn marker_fixture() -> String {
    concat!(
        "pub const RELEASE_VERSION: Option<&str> = None;\n",
        "pub const GIT_HASH: Option<&str> = None;\n",
        "release marker: pub const RELEASE_VERSION: Option<&str> = None;\n",
        "git marker: pub const GIT_HASH: Option<&str> = None;\n",
    )
    .to_owned()
}

#[test]
fn write_version_file_requires_exact_markers_and_updates_release_metadata() {
    let path = unique_fixture_path("metadata");
    fs::write(&path, marker_fixture()).expect("write version fixture");

    write_version_file(&path, "0.12.1.dev20261210", Some("deadbeef"))
        .expect("rewrite version fixture");
    let contents = fs::read_to_string(&path).expect("read rewritten version fixture");
    assert_eq!(contents.matches("Some(\"0.12.1.dev20261210\")").count(), 2);
    assert_eq!(contents.matches("Some(\"deadbeef\")").count(), 2);

    fs::write(&path, "pub const RELEASE_VERSION: Option<&str> = None;\n").expect("reset fixture");
    let error = write_version_file(&path, "0.12.1", None).expect_err("missing marker must fail");
    assert!(matches!(error, VersionError::InvalidMarkerCount { .. }));
    assert_eq!(
        fs::read_to_string(&path).expect("read failed fixture"),
        "pub const RELEASE_VERSION: Option<&str> = None;\n"
    );
    fs::remove_file(path).expect("remove version fixture");
}

#[test]
fn build_and_sdist_adapters_preserve_copy_and_rewrite_order() {
    let root = unique_fixture_path("adapter");
    let build_lib = root.join("build");
    let package = Path::new("jax");
    let target = build_lib.join(package).join("version.rs");
    fs::create_dir_all(target.parent().expect("target parent")).expect("create build fixture");
    fs::write(&target, marker_fixture()).expect("write stale build fixture");

    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let build_events = Arc::clone(&events);
    let result = run_build_py(
        &build_lib,
        package,
        "version.rs",
        None,
        "0.12.1.dev20261210",
        Some("deadbeef"),
        || {
            build_events
                .lock()
                .expect("event lock poisoned")
                .push(if target.exists() {
                    "base saw stale file".to_owned()
                } else {
                    "base saw removed file".to_owned()
                });
            fs::write(&target, marker_fixture()).map_err(VersionError::from)
        },
    );
    result.expect("build adapter");
    assert_eq!(
        *events.lock().expect("event lock poisoned"),
        vec!["base saw removed file"]
    );
    assert!(
        fs::read_to_string(&target)
            .expect("read built version")
            .contains("Some(\"0.12.1.dev20261210\")")
    );

    let sdist_target = root.join("sdist").join("jax").join("version.rs");
    fs::create_dir_all(sdist_target.parent().expect("sdist parent")).expect("create sdist fixture");
    let sdist_events = Arc::clone(&events);
    run_sdist(
        root.join("sdist").as_path(),
        package,
        "version.rs",
        None,
        "0.12.1.dev20261210",
        Some("deadbeef"),
        || {
            sdist_events
                .lock()
                .expect("event lock poisoned")
                .push("base release tree".to_owned());
            fs::write(&sdist_target, marker_fixture()).map_err(VersionError::from)
        },
    )
    .expect("sdist adapter");
    assert_eq!(
        *events.lock().expect("event lock poisoned"),
        vec!["base saw removed file", "base release tree"]
    );
    assert!(
        fs::read_to_string(&sdist_target)
            .expect("read sdist version")
            .contains("Some(\"0.12.1.dev20261210\")")
    );

    fs::remove_dir_all(root).expect("remove version adapter fixture");
}

#[test]
fn released_build_adapter_does_not_remove_or_rewrite() {
    let root = unique_fixture_path("released");
    let build_lib = root.join("build");
    let package = Path::new("jax");
    let target = build_lib.join(package).join("version.rs");
    fs::create_dir_all(target.parent().expect("target parent")).expect("create build fixture");
    fs::write(&target, "released source").expect("write released fixture");

    run_build_py(
        &build_lib,
        package,
        "version.rs",
        Some("0.12.1"),
        "ignored",
        Some("ignored"),
        || Ok::<_, BuildError>(()),
    )
    .expect("released build adapter");
    assert_eq!(fs::read_to_string(target).unwrap(), "released source");
    fs::remove_dir_all(root).expect("remove released fixture");
}
