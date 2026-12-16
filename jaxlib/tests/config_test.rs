//! End-to-end checks for the configuration C ABI and its Rust bindings.
//!
//! The fixture builds the Python-free native core and C ABI surface that live
//! under `jaxlib/native/config`, then loads the resulting shared library
//! through `ConfigLibrary`. The core keeps process-wide state, so this binary runs a
//! single scenario that registers its own options and asserts on them.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use jaxlib::config::{
    ConfigApiError, ConfigLibrary, ConfigValue, STATUS_ARITY, STATUS_INVALID_KEY, SnapshotKind,
};

#[derive(Debug, PartialEq, Eq)]
struct Text(&'static str);

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn native_sources() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("native")
        .join("config")
}

fn library_file_name() -> &'static str {
    if cfg!(windows) {
        "config_api.dll"
    } else {
        "libconfig_api.so"
    }
}

/// Compiles the native core and C ABI into a shared library for this process.
fn build_fixture_library() -> (PathBuf, PathBuf) {
    let sources = native_sources();
    let core = sources.join("config_core.cc");
    let api = sources.join("config_c_api.cc");
    assert!(
        core.is_file() && api.is_file(),
        "config core sources are missing: expected {} and {}",
        core.display(),
        api.display()
    );
    let compiler = std::env::var_os("CXX")
        .or_else(|| std::env::var_os("CC"))
        .expect("CXX or CC must name the fixture C++ compiler");
    let output_root = workspace_root().join("target").join(format!(
        "config-api-fixture-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&output_root).expect("create fixture output directory");
    let library = output_root.join(library_file_name());

    let mut command = Command::new(&compiler);
    command
        .arg("-std=c++17")
        .arg("-shared")
        .arg("-static-libgcc")
        .arg("-static-libstdc++");
    if !cfg!(windows) {
        command.arg("-fPIC");
    }
    command
        .arg("-I")
        .arg(native_sources())
        .arg(&core)
        .arg(&api)
        .arg("-o")
        .arg(&library);
    let result = command.output().expect("spawn the fixture C++ compiler");
    assert!(
        result.status.success(),
        "config ABI fixture failed to build with {:?}:\n{}",
        compiler,
        String::from_utf8_lossy(&result.stderr)
    );
    (output_root, library)
}

fn payload(value: &ConfigValue) -> &'static str {
    value
        .payload::<Text>()
        .map(|text| text.0)
        .expect("value payload is a Text")
}

fn arity_failure(error: ConfigApiError) -> (i32, String) {
    match error {
        ConfigApiError::Call { code, message } => (code, message),
        other => panic!("expected an arity call failure, got {other:?}"),
    }
}

#[test]
fn config_abi_preserves_native_state_semantics() {
    let (fixture_root, library_path) = build_fixture_library();
    let library = ConfigLibrary::open(&library_path).expect("load config ABI library");
    let api = library.api();

    let a = ConfigValue::new(Text("a-default"));
    let key_a = api
        .register("config_a", &a, true, true, true)
        .expect("register config_a");
    let b = ConfigValue::new(Text("b-default"));
    let key_b = api
        .register("config_b", &b, false, true, false)
        .expect("register config_b");
    let c = ConfigValue::new(Text("c-default"));
    let key_c = api
        .register("config_c", &c, false, false, true)
        .expect("register config_c");

    assert_eq!(api.count(), 3);
    assert_eq!(api.name(key_a).as_deref(), Some("config_a"));
    assert_eq!(api.name(key_b).as_deref(), Some("config_b"));
    assert_eq!(api.name(key_c).as_deref(), Some("config_c"));
    assert_eq!(api.name(-1), None);

    // A read returns the same value identity that was registered.
    let first = api.get(key_a).expect("read config_a");
    assert_eq!(first.identity(), a.identity());
    assert_eq!(payload(&first), "a-default");
    assert!(api.get_local(key_a).expect("read local config_a").is_none());

    // Local overrides win over the global value, and clearing restores it.
    let local = ConfigValue::new(Text("a-local"));
    api.set_local(key_a, Some(&local)).expect("set local");
    assert_eq!(payload(&api.get(key_a).expect("read config_a")), "a-local");
    assert_eq!(
        payload(&api.get_global(key_a).expect("read global config_a")),
        "a-default"
    );

    // Swapping returns the previous local value with its identity intact.
    let swapped = ConfigValue::new(Text("a-swapped"));
    let previous = api
        .swap_local(key_a, Some(&swapped))
        .expect("swap local")
        .expect("previous local was set");
    assert_eq!(previous.identity(), local.identity());
    assert_eq!(
        payload(&api.get(key_a).expect("read config_a")),
        "a-swapped"
    );
    assert!(
        api.swap_local(key_a, Some(&swapped))
            .expect("second swap")
            .is_some()
    );

    // A global update does not disturb the thread-local override.
    let global = ConfigValue::new(Text("a-global"));
    api.set_global(key_a, &global).expect("set global");
    assert_eq!(
        payload(&api.get(key_a).expect("read config_a")),
        "a-swapped"
    );
    api.set_local(key_a, None).expect("clear local");
    assert!(api.get_local(key_a).expect("read local config_a").is_none());
    assert_eq!(payload(&api.get(key_a).expect("read config_a")), "a-global");
    assert_eq!(
        payload(&api.get_global(key_a).expect("read global config_a")),
        "a-global"
    );

    // Repeated read/clone/drop cycles must balance the native reference count:
    // a missing or doubled release would abort on the first mismatch.
    for _ in 0..1_000 {
        let current = api.get(key_a).expect("read config_a");
        let cloned = current.clone();
        assert_eq!(cloned.identity(), current.identity());
        drop(cloned);
        drop(current);
    }

    let local_b = ConfigValue::new(Text("b-local"));
    api.set_local(key_b, Some(&local_b)).expect("set local b");

    // Snapshots keep registration order, names stay parallel, and values
    // resolve local-or-global.
    let jit = api.snapshot(SnapshotKind::Jit).expect("jit snapshot");
    let jit_names = api
        .snapshot_names(SnapshotKind::Jit)
        .expect("jit snapshot names");
    assert_eq!(jit_names, vec!["config_a".to_owned()]);
    assert_eq!(jit.len(), 1);
    assert_eq!(payload(&jit[0]), "a-global");
    assert_eq!(jit[0].identity(), global.identity());

    let trace = api.snapshot(SnapshotKind::Trace).expect("trace snapshot");
    let trace_names = api
        .snapshot_names(SnapshotKind::Trace)
        .expect("trace snapshot names");
    assert_eq!(
        trace_names,
        vec!["config_a".to_owned(), "config_b".to_owned()]
    );
    assert_eq!(payload(&trace[0]), "a-global");
    assert_eq!(payload(&trace[1]), "b-local");
    assert_eq!(trace[1].identity(), local_b.identity());

    // Context tuples require exactly one entry per registered key and report
    // the original native diagnostics.
    let (code, message) = arity_failure(
        api.set_local_jaxpr_eqn_ctx(&[None])
            .expect_err("one entry for two context keys"),
    );
    assert_eq!(code, STATUS_ARITY);
    assert_eq!(message, "Invalid tuple size for set_local_jaxpr_eqn_ctx");

    let (code, message) = arity_failure(
        api.swap_local_jaxpr_eqn_ctx(&[None])
            .expect_err("one entry for two context keys"),
    );
    assert_eq!(code, STATUS_ARITY);
    assert_eq!(message, "Invalid tuple size for swap_local_jaxpr_eqn_ctx");

    // Exact arity applies entries in registration order and preserves unset.
    let eqn_value = ConfigValue::new(Text("a-eqn"));
    api.set_local_jaxpr_eqn_ctx(&[Some(&eqn_value), None])
        .expect("set context");
    assert_eq!(payload(&api.get(key_a).expect("read config_a")), "a-eqn");
    assert_eq!(
        payload(&api.get(key_c).expect("read config_c")),
        "c-default"
    );

    let previous = api
        .swap_local_jaxpr_eqn_ctx(&[None, None])
        .expect("swap context");
    assert_eq!(previous.len(), 2);
    let previous_a = previous[0].as_ref().expect("config_a had a local value");
    assert_eq!(previous_a.identity(), eqn_value.identity());
    assert!(previous[1].is_none());
    assert_eq!(payload(&api.get(key_a).expect("read config_a")), "a-global");

    // Unknown keys fail with the native diagnostic instead of a silent value.
    let unregistered = i32::try_from(api.count()).expect("registry size fits in i32");
    match api.get(unregistered).expect_err("unregistered key") {
        ConfigApiError::Call { code, message } => {
            assert_eq!(code, STATUS_INVALID_KEY);
            assert_eq!(message, "invalid configuration key");
        }
        other => panic!("expected an invalid-key failure, got {other:?}"),
    }

    library.close().expect("close config ABI library");
    drop((a, b, c, local, swapped, previous));

    // The library is unloaded, so its files can be removed.
    std::fs::remove_dir_all(Path::new(&fixture_root)).expect("remove fixture directory");
}

#[test]
fn config_library_reports_missing_files() {
    let missing = workspace_root()
        .join("target")
        .join("config-api-missing")
        .join(library_file_name());
    let result = ConfigLibrary::open(&missing);
    assert!(
        matches!(&result, Err(ConfigApiError::LibraryOpen { path, .. }) if path == &missing),
        "expected a library-open failure for {}",
        missing.display()
    );
}
