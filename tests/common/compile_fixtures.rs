use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct BuiltLibrary {
    pub library: PathBuf,
    pub dependency_directories: Vec<PathBuf>,
}

pub fn build_library(manifest_dir: &Path, target_dir: Option<&Path>) -> BuiltLibrary {
    let mut command = Command::new("cargo");
    command.current_dir(manifest_dir).args([
        "build",
        "--lib",
        "--message-format=json-render-diagnostics",
    ]);
    if let Some(target_dir) = target_dir {
        command.env("CARGO_TARGET_DIR", target_dir);
    }
    let output = command.output().expect("invoke cargo build for fixture");
    assert!(
        output.status.success(),
        "cargo build failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let mut library = None;
    let mut dependency_directories = BTreeSet::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if message.get("reason").and_then(serde_json::Value::as_str) != Some("compiler-artifact") {
            continue;
        }
        let is_jax_library = message
            .get("target")
            .and_then(|target| target.get("name"))
            .and_then(serde_json::Value::as_str)
            == Some("jax");
        let Some(filenames) = message
            .get("filenames")
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        for filename in filenames.iter().filter_map(serde_json::Value::as_str) {
            let path = PathBuf::from(filename);
            let extension = path.extension().and_then(|extension| extension.to_str());
            if (matches!(extension, Some("rlib" | "rmeta" | "dll" | "dylib" | "so"))
                || filename.ends_with(".dll.a"))
                && let Some(parent) = path.parent()
            {
                dependency_directories.insert(parent.to_owned());
            }
            if extension == Some("rlib") && is_jax_library {
                library = Some(path);
            }
        }
    }

    BuiltLibrary {
        library: library.expect("cargo did not report the current jax rlib"),
        dependency_directories: dependency_directories.into_iter().collect(),
    }
}

pub fn compile_fixture(
    manifest_dir: &Path,
    build: &BuiltLibrary,
    fixture: &str,
    expected_diagnostic: Option<&str>,
    label: &str,
) {
    let source = manifest_dir.join("tests").join("fixtures").join(fixture);
    let output = std::env::temp_dir().join(format!(
        "rust-jax-{label}-{}-{}-{}.rlib",
        std::process::id(),
        fixture.replace(['/', '\\', '.'], "-"),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before epoch")
            .as_nanos()
    ));
    let mut command = Command::new("rustc");
    command
        .arg("--edition=2024")
        .arg("--crate-type=lib")
        .arg(&source)
        .arg("--extern")
        .arg(format!("jax={}", build.library.display()));
    for directory in &build.dependency_directories {
        command
            .arg("-L")
            .arg(format!("dependency={}", directory.display()));
    }
    let result = command
        .arg("-o")
        .arg(&output)
        .output()
        .expect("invoke rustc fixture");
    let stderr = String::from_utf8_lossy(&result.stderr);
    match expected_diagnostic {
        None => assert!(
            result.status.success(),
            "fixture {fixture} failed: {stderr}"
        ),
        Some(expected_diagnostic) => {
            assert!(
                !result.status.success(),
                "fixture {fixture} unexpectedly compiled"
            );
            assert!(
                stderr.contains(expected_diagnostic),
                "fixture {fixture} did not emit `{expected_diagnostic}`: {stderr}"
            );
            assert!(
                !stderr.contains("can't find crate") && !stderr.contains("could not find crate"),
                "fixture {fixture} failed outside the macro: {stderr}"
            );
        }
    }
    let _ = std::fs::remove_file(output);
}
