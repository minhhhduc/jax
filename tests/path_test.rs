use std::ffi::OsString;
use std::fs;
use std::path::{Path as FsPath, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use jax::_src::path::{self, Path};

static NEXT_TEMP_PATH: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let sequence = NEXT_TEMP_PATH.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rust-jax-path-{label}-{}-{sequence}",
        std::process::id()
    ))
}

fn remove_directory(path: &FsPath) {
    if path.exists() {
        fs::remove_dir_all(path).expect("temporary path should be removable");
    }
}

fn remove_nested_directory(path: &FsPath, ancestor_count: usize) {
    let root = path
        .ancestors()
        .nth(ancestor_count)
        .expect("temporary path should have a root ancestor")
        .to_path_buf();
    remove_directory(&root);
}

#[test]
fn empty_output_directory_returns_none_without_resolving_environment() {
    let result = path::make_jax_dump_dir_with_env("", |_| {
        panic!("empty output must not inspect the environment");
    });

    assert_eq!(result.expect("empty output is not an error"), None);
}

#[test]
fn nested_output_directory_is_created_and_existing_directory_is_reused() {
    let directory = unique_temp_path("nested").join("one").join("two");
    let expected = Some(directory.clone());

    let first = path::make_jax_dump_dir(directory.to_str().expect("temporary path is UTF-8"))
        .expect("recursive creation should succeed");
    assert_eq!(first, expected);
    assert!(directory.is_dir());

    let second = path::make_jax_dump_dir(directory.to_str().expect("temporary path is UTF-8"))
        .expect("existing directory should be accepted");
    assert_eq!(second, expected);

    remove_nested_directory(&directory, 2);
}

#[test]
fn filesystem_creation_errors_are_returned() {
    let root = unique_temp_path("error");
    fs::create_dir_all(&root).expect("temporary root should be creatable");
    let file = root.join("not-a-directory");
    fs::write(&file, b"blocker").expect("temporary blocker should be writable");
    let target = file.join("child");

    let result = path::make_jax_dump_dir(target.to_str().expect("temporary path is UTF-8"));

    assert!(result.is_err(), "create_dir_all errors must be propagated");
    remove_directory(&root);
}

#[test]
fn sponge_requires_a_nonempty_undeclared_outputs_directory() {
    let expected = "Got output directory (e.g., via JAX_DUMP_IR_TO) 'sponge' but TEST_UNDECLARED_OUTPUTS_DIR is not defined.";

    let missing = path::make_jax_dump_dir_with_env("sponge", |_| None).unwrap_err();
    assert_eq!(missing.to_string(), expected);

    let empty = path::make_jax_dump_dir_with_env("sponge", |_| Some(OsString::new())).unwrap_err();
    assert_eq!(empty.to_string(), expected);
}

#[test]
fn sponge_uses_injected_output_directory_and_creates_it() {
    let directory = unique_temp_path("sponge").join("output");
    let expected = Some(directory.clone());
    let environment_value = directory.as_os_str().to_owned();

    let result = path::make_jax_dump_dir_with_env("sponge", move |name| {
        assert_eq!(name, "TEST_UNDECLARED_OUTPUTS_DIR");
        Some(environment_value)
    })
    .expect("configured sponge directory should be created");

    assert_eq!(result, expected);
    assert!(directory.is_dir());
    remove_nested_directory(&directory, 1);
}

#[test]
fn function_like_macro_shares_function_behavior_and_evaluates_input_once() {
    let mut evaluations = 0;
    let result = jax::make_jax_dump_dir!({
        evaluations += 1;
        ""
    });

    assert_eq!(evaluations, 1);
    assert_eq!(result.expect("empty output is not an error"), None);
}

#[test]
fn local_path_alias_is_a_pathbuf_without_cloud_backend() {
    let path: Path = PathBuf::from("local/output");

    assert_eq!(path, PathBuf::from("local/output"));
    assert!(path.is_relative());
}
