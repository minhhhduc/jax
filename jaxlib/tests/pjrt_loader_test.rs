use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use jaxlib::pjrt_c_api::{PJRT_API_MAJOR, PJRT_API_MINOR, PjrtAbiError};
use jaxlib::pjrt_loader::{PjrtApiLoader, PjrtLoaderError};

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("native/tests")
}

fn build_fixtures() -> (PathBuf, Vec<PathBuf>) {
    let compiler = std::env::var_os("CC").expect("CC must name the required fixture compiler");
    let compiler_path = PathBuf::from(&compiler);
    let target = Command::new(&compiler_path)
        .arg("-dumpmachine")
        .output()
        .expect("probe configured fixture compiler target");
    assert!(target.status.success(), "CC -dumpmachine failed");
    assert_eq!(
        String::from_utf8_lossy(&target.stdout).trim(),
        "x86_64-w64-mingw32",
        "PJRT loader fixtures require the current x86_64 Windows MinGW target"
    );
    let output_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .join("target")
        .join(format!(
            "pjrt-loader-fixtures-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        ));
    std::fs::create_dir_all(&output_root).expect("create fixture output directory");
    let extension = if cfg!(windows) { "dll" } else { "so" };
    let names = [
        "pjrt_loader_valid",
        "pjrt_loader_wrong_major",
        "pjrt_loader_short_table",
        "pjrt_loader_missing_symbol",
        "pjrt_loader_null_api",
    ];
    let mut outputs = Vec::new();
    for name in names {
        let source = fixture_root().join(format!("{name}.c"));
        let output = output_root.join(format!("{name}.{extension}"));
        let mut command = Command::new(&compiler_path);
        command.arg("-shared");
        command.arg(&source).arg("-o").arg(&output);
        let result = command.output().expect("spawn configured fixture compiler");
        assert!(
            result.status.success(),
            "C fixture failed: {}\n{}",
            source.display(),
            String::from_utf8_lossy(&result.stderr)
        );
        outputs.push(output);
    }
    (output_root, outputs)
}

fn fixture_path<'a>(outputs: &'a [PathBuf], name: &str) -> &'a Path {
    outputs
        .iter()
        .find(|path| path.file_stem().is_some_and(|stem| stem == name))
        .expect("fixture was built")
}

fn cleanup_fixture_root(root: PathBuf) {
    let root = std::fs::canonicalize(&root).expect("fixture root must be absolute");
    let target_root = std::fs::canonicalize(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .join("target"),
    )
    .expect("target root must exist");
    assert!(
        root.starts_with(&target_root),
        "fixture cleanup escaped target root: {}",
        root.display()
    );
    for entry in std::fs::read_dir(&root).expect("read fixture output directory") {
        let path = entry.expect("read fixture directory entry").path();
        assert!(
            path.starts_with(&root),
            "fixture cleanup escaped output root"
        );
        std::fs::remove_file(path).expect("unload must permit fixture file removal");
    }
    std::fs::remove_dir(&root).expect("remove exact fixture output directory");
}

#[cfg(windows)]
#[test]
fn real_c_fixture_loads_and_keeps_api_tied_to_owner() {
    let (root, outputs) = build_fixtures();
    let valid = fixture_path(&outputs, "pjrt_loader_valid");
    // SAFETY: The fixture is compiled from the pinned C header and exports
    // the exact non-unwinding GetPjrtApi ABI with a process-live static table.
    let mut loader = unsafe { PjrtApiLoader::load(valid) }.expect("valid C fixture should load");
    assert_eq!(loader.metadata().major_version, PJRT_API_MAJOR);
    assert_eq!(loader.metadata().minor_version, PJRT_API_MINOR);
    let view = loader.api().expect("open loader should produce API view");
    assert_eq!(view.metadata(), loader.metadata());
    assert!(!view.as_ptr().is_null());
    loader.close().expect("fixture handle should close");
    assert!(matches!(loader.api(), Err(PjrtLoaderError::HandleClosed)));
    cleanup_fixture_root(root);
}

#[cfg(windows)]
#[test]
fn missing_symbol_is_reported_and_library_is_cleaned_up() {
    let (root, outputs) = build_fixtures();
    let missing = fixture_path(&outputs, "pjrt_loader_missing_symbol");
    // SAFETY: The missing-symbol fixture is a trusted native test DSO; no
    // foreign entry point is reached because symbol resolution fails first.
    let error = unsafe { PjrtApiLoader::load(missing) }.unwrap_err();
    assert!(matches!(error, PjrtLoaderError::SymbolMissing { .. }));
    cleanup_fixture_root(root);
}

#[cfg(windows)]
#[test]
fn version_and_struct_size_failures_happen_before_use() {
    let (root, outputs) = build_fixtures();
    let wrong_major = fixture_path(&outputs, "pjrt_loader_wrong_major");
    // SAFETY: The fixture uses the pinned C ABI and only returns static test
    // storage; validation rejects its incompatible version before use.
    let error = unsafe { PjrtApiLoader::load(wrong_major) }.unwrap_err();
    assert!(matches!(
        error,
        PjrtLoaderError::Abi(PjrtAbiError::MajorVersionMismatch { .. })
    ));

    let short_table = fixture_path(&outputs, "pjrt_loader_short_table");
    // SAFETY: The fixture uses the pinned C ABI and validation rejects its
    // undersized prefix before reading version fields.
    let error = unsafe { PjrtApiLoader::load(short_table) }.unwrap_err();
    assert!(matches!(
        error,
        PjrtLoaderError::Abi(PjrtAbiError::StructSizeTooSmall { .. })
    ));
    let null_api = fixture_path(&outputs, "pjrt_loader_null_api");
    // SAFETY: The fixture uses the pinned C ABI and returns null; validation
    // rejects it before any foreign table read.
    let error = unsafe { PjrtApiLoader::load(null_api) }.unwrap_err();
    assert!(matches!(
        error,
        PjrtLoaderError::Abi(PjrtAbiError::NullApiPointer)
    ));
    cleanup_fixture_root(root);
}

#[cfg(windows)]
#[test]
fn invalid_and_nul_paths_are_owned_errors() {
    let missing = PathBuf::from(format!(
        "target/pjrt-no-such-{}-{}.dll",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos()
    ));
    assert!(matches!(
        // SAFETY: No library exists at this path, so no foreign code runs.
        unsafe { PjrtApiLoader::load(&missing) },
        Err(PjrtLoaderError::LibraryOpen { .. })
    ));
    let nul_path = PathBuf::from("pjrt\0library.dll");
    assert!(matches!(
        // SAFETY: Interior-NUL validation rejects the path before OS loading.
        unsafe { PjrtApiLoader::load(&nul_path) },
        Err(PjrtLoaderError::PathContainsNul { .. })
    ));
}
