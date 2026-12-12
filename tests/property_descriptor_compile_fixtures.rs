use std::path::{Path, PathBuf};
use std::process::Command;

fn collect_library_dirs(directory: &Path, output: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().and_then(|name| name.to_str()) == Some("out") {
                output.push(path.clone());
            }
            collect_library_dirs(&path, output);
        }
    }
}

fn rust_library(manifest_dir: &Path) -> (PathBuf, Vec<PathBuf>) {
    let build = manifest_dir.join("target").join("debug").join("build");
    let mut directories = Vec::new();
    collect_library_dirs(&build, &mut directories);
    let library = directories
        .iter()
        .flat_map(|directory| std::fs::read_dir(directory).into_iter().flatten())
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("libjax-") && name.ends_with(".rlib"))
        })
        .expect("built jax rlib");
    (library, directories)
}

fn compile_fixture(manifest_dir: &Path, fixture: &str, expected_success: bool) {
    let source = manifest_dir.join("tests").join("fixtures").join(fixture);
    let output = manifest_dir
        .join("target")
        .join(format!("property-descriptor-{fixture}.rlib"));
    let (library, library_directories) = rust_library(manifest_dir);
    let mut command = Command::new("rustc");
    command
        .arg("--edition=2024")
        .arg("--crate-type=lib")
        .arg(&source)
        .arg("--extern")
        .arg(format!("jax={}", library.display()));
    for directory in library_directories {
        command
            .arg("-L")
            .arg(format!("dependency={}", directory.display()));
    }
    let result = command
        .arg("-o")
        .arg(output)
        .output()
        .expect("invoke rustc fixture");
    assert_eq!(
        result.status.success(),
        expected_success,
        "fixture {fixture} produced: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn valid_property_fixture_compiles_as_a_real_external_crate() {
    compile_fixture(
        Path::new(env!("CARGO_MANIFEST_DIR")),
        "property_descriptor_valid.rs",
        true,
    );
}

#[test]
fn invalid_property_fixture_rejects_parser_boundary_forms() {
    compile_fixture(
        Path::new(env!("CARGO_MANIFEST_DIR")),
        "property_descriptor_invalid.rs",
        false,
    );
}
