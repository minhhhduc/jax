use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use jaxlib::config::ConfigLibrary;
use jaxlib::guard::{
    GarbageCollectionGuardLevel, GuardApi, TransferGuardAction, TransferGuardKind,
    TransferGuardLevel,
};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

fn build_guard_fixture() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = manifest.join("native").join("config");
    let guard = manifest.join("native").join("guard");
    let root = manifest.join("target").join(format!(
        "guard-fixture-{}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed),
    ));
    std::fs::create_dir_all(&root).unwrap();
    let output = root.join(if cfg!(windows) {
        "guard_fixture.dll"
    } else {
        "libguard_fixture.so"
    });
    let compiler = std::env::var_os("CXX")
        .or_else(|| std::env::var_os("CC"))
        .expect("CXX or CC must name the fixture compiler");
    let mut command = Command::new(compiler);
    command
        .arg("-std=c++17")
        .arg("-shared")
        .arg("-static-libgcc")
        .arg("-static-libstdc++");
    if !cfg!(windows) {
        command.arg("-fPIC");
    }
    let output_result = command
        .arg("-I")
        .arg(&config)
        .arg("-I")
        .arg(&guard)
        .arg(config.join("config_core.cc"))
        .arg(config.join("config_c_api.cc"))
        .arg(guard.join("guard_core.cc"))
        .arg("-o")
        .arg(&output)
        .output()
        .expect("spawn guard fixture compiler");
    assert!(
        output_result.status.success(),
        "guard fixture failed: {}",
        String::from_utf8_lossy(&output_result.stderr)
    );
    output
}

fn fixture_api() -> (ConfigLibrary, GuardApi) {
    let library = ConfigLibrary::open(&build_guard_fixture()).expect("load guard fixture");
    let api = library
        .guard_api()
        .expect("guard API must come from the selected library");
    (library, api)
}

#[test]
fn state_aliases_defaults_and_actions_are_native() {
    let (_library, api) = fixture_api();
    let global = api.global_state();
    let alias = global.clone();
    let thread = api.thread_local_state();
    global
        .set_transfer(
            TransferGuardKind::HostToDevice,
            Some(TransferGuardLevel::Log),
        )
        .unwrap();
    assert_eq!(
        alias.transfer(TransferGuardKind::HostToDevice).unwrap(),
        Some(TransferGuardLevel::Log)
    );
    assert_eq!(
        thread.transfer(TransferGuardKind::HostToDevice).unwrap(),
        None
    );
    assert_eq!(
        api.transfer_action(TransferGuardKind::HostToDevice, false),
        TransferGuardAction::Log
    );
    thread
        .set_transfer(
            TransferGuardKind::HostToDevice,
            Some(TransferGuardLevel::Disallow),
        )
        .unwrap();
    assert_eq!(
        api.transfer_action(TransferGuardKind::HostToDevice, false),
        TransferGuardAction::Disallow
    );
    thread
        .set_transfer(TransferGuardKind::HostToDevice, None)
        .unwrap();
    global
        .set_transfer(TransferGuardKind::HostToDevice, None)
        .unwrap();
    assert_eq!(
        api.garbage_collection_level(),
        GarbageCollectionGuardLevel::Allow
    );
}

#[test]
fn transfer_formatter_is_lazy_and_native_status_is_preserved() {
    let (_library, api) = fixture_api();
    let global = api.global_state();
    global
        .set_transfer(
            TransferGuardKind::DeviceToDevice,
            Some(TransferGuardLevel::Allow),
        )
        .unwrap();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_for_formatter = Arc::clone(&calls);
    api.apply_transfer(TransferGuardKind::DeviceToDevice, move || {
        calls_for_formatter.fetch_add(1, Ordering::SeqCst);
        Ok::<_, &'static str>("unused".to_owned())
    })
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    global
        .set_transfer(
            TransferGuardKind::DeviceToDevice,
            Some(TransferGuardLevel::Disallow),
        )
        .unwrap();
    let error = api
        .apply_transfer(TransferGuardKind::DeviceToDevice, || {
            Ok::<_, &'static str>("payload".to_owned())
        })
        .unwrap_err();
    assert_eq!(error.code, jaxlib::guard::STATUS_INVALID_ARGUMENT);
    assert_eq!(
        error.message,
        "Disallowed device-to-device transfer: payload"
    );
    global
        .set_transfer(
            TransferGuardKind::DeviceToDevice,
            Some(TransferGuardLevel::Log),
        )
        .unwrap();
    let callback = api.apply_transfer(TransferGuardKind::DeviceToDevice, || {
        Err::<String, _>("formatter failed")
    });
    assert_eq!(
        callback.unwrap_err().code,
        jaxlib::guard::STATUS_CALLBACK_ERROR
    );
    global
        .set_transfer(TransferGuardKind::DeviceToDevice, None)
        .unwrap();
}

#[test]
fn explicit_flags_and_gc_state_are_live_handles() {
    let (_library, api) = fixture_api();
    let thread = api.thread_local_state();
    thread.set_explicit_device_put(true).unwrap();
    assert!(thread.explicit_device_put().unwrap());
    thread.set_explicit_device_put(false).unwrap();
    thread
        .set_garbage_collection(Some(GarbageCollectionGuardLevel::Fatal))
        .unwrap();
    assert_eq!(
        thread.garbage_collection().unwrap(),
        Some(GarbageCollectionGuardLevel::Fatal)
    );
    thread.set_garbage_collection(None).unwrap();
    assert_eq!(thread.garbage_collection().unwrap(), None);
}

#[test]
fn thread_guard_skips_unset_probe_and_scans_first_device_twice() {
    let (_library, api) = fixture_api();
    api.update_thread_guard(false).unwrap();
    let untouched = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let untouched_probe = Arc::clone(&untouched);
    api.check_thread_guard(0, move |_| {
        untouched_probe.fetch_add(1, Ordering::SeqCst);
        Ok::<_, &'static str>(0)
    })
    .unwrap();
    assert_eq!(untouched.load(Ordering::SeqCst), 0);
    api.update_thread_guard(true).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_probe = Arc::clone(&seen);
    api.check_thread_guard(3, move |index| {
        seen_probe.lock().unwrap().push(index);
        Ok::<_, &'static str>(if index == 2 { 1 } else { 0 })
    })
    .unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![0, 0, 1]);
    api.update_thread_guard(false).unwrap();
}

#[test]
fn separate_selected_libraries_keep_independent_global_state() {
    let (_first_library, first) = fixture_api();
    let (_second_library, second) = fixture_api();
    first
        .global_state()
        .set_transfer(
            TransferGuardKind::DeviceToHost,
            Some(TransferGuardLevel::Disallow),
        )
        .unwrap();
    assert_eq!(
        first.transfer_action(TransferGuardKind::DeviceToHost, false),
        TransferGuardAction::Disallow
    );
    assert_eq!(
        second.transfer_action(TransferGuardKind::DeviceToHost, false),
        TransferGuardAction::Allow
    );
    first
        .global_state()
        .set_transfer(TransferGuardKind::DeviceToHost, None)
        .unwrap();
}
