use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use jax::_src::hardware_utils::{
    BigInt, LogLevel, TpuVersion, emit_log_for_test, get_shm_size_in_mb, has_visible_nvidia_gpu,
    num_available_amd_gpus, num_available_tpu_chips_and_device_id,
    scan_amd_gpu_properties_for_test, scan_tpu_vendor_paths_for_test, set_log_handler,
    transparent_hugepages_enabled,
};
use jax::_src::logging_config::{self, CppMinLogLevelProvider, LogLevel as ConfigLogLevel};

static LOG_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

#[test]
fn tpu_version_values_match_the_upstream_int_enum() {
    assert_eq!(TpuVersion::v2 as i32, 0);
    assert_eq!(TpuVersion::v3 as i32, 1);
    assert_eq!(TpuVersion::plc as i32, 2);
    assert_eq!(TpuVersion::v4 as i32, 3);
    assert_eq!(TpuVersion::v5p as i32, 4);
    assert_eq!(TpuVersion::v5e as i32, 5);
    assert_eq!(TpuVersion::v6e as i32, 6);
    assert_eq!(TpuVersion::tpu7x as i32, 7);
    assert_eq!(TpuVersion::tpu8i as i32, 8);
    assert_eq!(TpuVersion::tpu8t as i32, 9);
}

#[test]
fn tpu_probe_reports_only_recognized_primary_pci_functions() {
    let (chip_count, version) = num_available_tpu_chips_and_device_id().unwrap();

    assert_eq!(chip_count == BigInt::from(0_u8), version.is_none());
}

#[test]
fn tpu_probe_preserves_traversal_order_for_last_detected_version() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before Unix epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rust_jax_hardware_tpu_order_{}_{}",
        std::process::id(),
        unique
    ));
    let first = root.join("0000-00-01.0");
    let second = root.join("0000-00-02.0");
    std::fs::create_dir_all(&first).expect("create first PCI fixture");
    std::fs::create_dir_all(&second).expect("create second PCI fixture");
    std::fs::write(first.join("vendor"), "0x1ae0\n").expect("write first vendor");
    std::fs::write(first.join("device"), "0x0027\n").expect("write first device");
    std::fs::write(second.join("vendor"), "0x1ae0\n").expect("write second vendor");
    std::fs::write(second.join("device"), "0x007c\n").expect("write second device");

    let (count, last_version) =
        scan_tpu_vendor_paths_for_test([second.join("vendor"), first.join("vendor")]).unwrap();
    assert_eq!(count, BigInt::from(2_u8));
    assert_eq!(last_version, Some(TpuVersion::v3));

    let (count, last_version) =
        scan_tpu_vendor_paths_for_test([first.join("vendor"), second.join("vendor")]).unwrap();
    assert_eq!(count, BigInt::from(2_u8));
    assert_eq!(last_version, Some(TpuVersion::tpu8t));

    let missing = root.join("0000-00-03.0").join("vendor");
    let error = scan_tpu_vendor_paths_for_test([missing]).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::NotFound);

    let controls = root.join("0000-00-03.0");
    std::fs::create_dir_all(&controls).expect("create control fixture");
    std::fs::write(controls.join("vendor"), "\u{001c}0x1ae0\u{001f}")
        .expect("write control vendor");
    std::fs::write(controls.join("device"), "\u{001c}0x0027\u{001f}")
        .expect("write control device");
    let (count, last_version) = scan_tpu_vendor_paths_for_test([controls.join("vendor")]).unwrap();
    assert_eq!(count, BigInt::from(1_u8));
    assert_eq!(last_version, Some(TpuVersion::v3));

    std::fs::remove_dir_all(root).expect("remove TPU fixture");
}

#[test]
fn nvidia_probe_matches_the_known_device_nodes() {
    let expected = ["/dev/nvidia0", "/dev/nvidiactl", "/dev/dxg"]
        .iter()
        .any(|path| Path::new(path).exists());

    assert_eq!(has_visible_nvidia_gpu(), expected);
}

#[test]
fn transparent_hugepage_probe_matches_the_kernel_setting_when_present() {
    let path = Path::new("/sys/kernel/mm/transparent_hugepage/enabled");
    let expected = path.exists()
        && std::fs::read_to_string(path)
            .map(|contents| contents.trim() == "[always] madvise never")
            .unwrap_or(false);

    assert_eq!(transparent_hugepages_enabled().unwrap(), expected);
}

#[test]
fn amd_probe_returns_a_count_or_the_documented_probe_failure_sentinel() {
    let count = num_available_amd_gpus(None);
    assert!(count >= BigInt::from(-1_i8));

    let capped = num_available_amd_gpus(Some(BigInt::from(1_u8)));
    assert!(capped >= BigInt::from(-1_i8) && capped <= BigInt::from(1_u8));
    if count >= BigInt::from(0_u8) && capped >= BigInt::from(0_u8) {
        assert!(capped <= count);
    }
}

#[test]
fn shared_memory_probe_returns_a_nonnegative_finite_size() {
    let size_mb = get_shm_size_in_mb();

    assert!(size_mb.is_finite());
    assert!(size_mb >= 0.0);
}

#[test]
fn hardware_logging_preserves_debug_and_warning_levels() {
    let _guard = LOG_TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let messages = Arc::new(Mutex::new(Vec::<(LogLevel, String)>::new()));
    let captured = Arc::clone(&messages);
    set_log_handler(Some(Arc::new(move |level, message| {
        captured
            .lock()
            .expect("capture lock poisoned")
            .push((level, message.to_owned()));
    })));

    emit_log_for_test(LogLevel::Debug, "debug probe failure");
    emit_log_for_test(LogLevel::Warning, "warning probe failure");
    set_log_handler(None);

    assert_eq!(
        *messages.lock().expect("capture lock poisoned"),
        vec![
            (LogLevel::Debug, "debug probe failure".to_owned()),
            (LogLevel::Warning, "warning probe failure".to_owned()),
        ]
    );
}

#[test]
fn amd_property_probe_preserves_ascii_errors_and_bigint_stop_thresholds() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before Unix epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rust_jax_hardware_amd_{}_{}",
        std::process::id(),
        unique
    ));
    std::fs::create_dir_all(&root).expect("create AMD fixture");
    let first = root.join("first");
    let second = root.join("second");
    let non_ascii = root.join("non_ascii");
    let at_limit = root.join("at_limit");
    let over_limit = root.join("over_limit");
    std::fs::write(&first, "simd_count 1\n").expect("write first properties");
    std::fs::write(&second, "simd_count 2\n").expect("write second properties");
    std::fs::write(&non_ascii, "simd_count 1\u{00a0}\n").expect("write non-ASCII properties");
    std::fs::write(&at_limit, format!("simd_count {}\n", "7".repeat(4300)))
        .expect("write 4300-digit properties");
    std::fs::write(&over_limit, format!("simd_count {}\n", "7".repeat(4301)))
        .expect("write 4301-digit properties");

    assert_eq!(
        scan_amd_gpu_properties_for_test([first.clone(), second.clone()], Some(BigInt::from(0))),
        BigInt::from(1_u8)
    );
    assert_eq!(
        scan_amd_gpu_properties_for_test([first.clone(), second.clone()], Some(BigInt::from(-1))),
        BigInt::from(1_u8)
    );
    let huge_stop = BigInt::from(1_u8) << 130;
    assert_eq!(
        scan_amd_gpu_properties_for_test([first, second], Some(huge_stop)),
        BigInt::from(2_u8)
    );
    assert_eq!(
        scan_amd_gpu_properties_for_test([at_limit], None),
        BigInt::from(1_u8)
    );

    let _guard = LOG_TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let records = Arc::new(Mutex::new(Vec::<(LogLevel, String)>::new()));
    let captured = Arc::clone(&records);
    set_log_handler(Some(Arc::new(move |level, message| {
        captured.lock().unwrap().push((level, message.to_owned()));
    })));
    assert_eq!(
        scan_amd_gpu_properties_for_test([non_ascii, over_limit], None),
        BigInt::from(0_u8)
    );
    set_log_handler(None);
    let records = records.lock().unwrap();
    assert_eq!(records.len(), 2);
    assert!(records.iter().all(|record| record.0 == LogLevel::Debug));
    assert!(
        records
            .iter()
            .all(|record| record.1.contains("Failed to read KFD node file"))
    );
    drop(records);
    std::fs::remove_dir_all(root).expect("remove AMD fixture");
}

#[test]
fn hardware_log_callback_runs_outside_the_handler_lock() {
    let _guard = LOG_TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    set_log_handler(Some(Arc::new(|_, _| set_log_handler(None))));
    emit_log_for_test(LogLevel::Debug, "reentrant callback");
    set_log_handler(None);
}

#[test]
fn configured_logging_routes_hardware_producer_events_by_module_and_level() {
    let _guard = LOG_TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    logging_config::update_debug_log_modules(None);
    logging_config::set_output_sink(None);
    logging_config::set_cpp_min_log_level_provider(None);
    let provider: CppMinLogLevelProvider = Arc::new(|_| Ok(()));
    logging_config::set_cpp_min_log_level_provider(Some(provider));
    let records = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&records);
    logging_config::set_output_sink(Some(Arc::new(move |record| {
        captured.lock().unwrap().push(record.clone());
    })));
    set_log_handler(None);

    logging_config::update_logging_level_global(Some("WARNING")).unwrap();
    emit_log_for_test(LogLevel::Debug, "probe debug event");
    assert!(records.lock().unwrap().is_empty());

    logging_config::update_debug_log_modules(Some("jax._src.hardware_utils"));
    emit_log_for_test(LogLevel::Debug, "probe debug event");
    let records = records.lock().unwrap();
    assert_eq!(records.len(), 2);
    assert!(records.iter().all(|record| {
        record.level == ConfigLogLevel::Debug
            && record.logger_name == "jax._src.hardware_utils"
            && record.message == "probe debug event"
    }));
    drop(records);

    logging_config::update_debug_log_modules(None);
    logging_config::update_logging_level_global(None).unwrap();
    logging_config::set_output_sink(None);
    logging_config::set_cpp_min_log_level_provider(None);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_shared_memory_probe_reports_capacity_when_dev_shm_exists() {
    if std::path::Path::new("/dev/shm").exists() {
        assert!(get_shm_size_in_mb() > 0.0);
    }
}

#[test]
fn function_like_macros_forward_to_the_same_hardware_probes() {
    assert_eq!(
        jax::num_available_tpu_chips_and_device_id!().unwrap(),
        num_available_tpu_chips_and_device_id().unwrap()
    );
    assert_eq!(jax::has_visible_nvidia_gpu!(), has_visible_nvidia_gpu());
    assert_eq!(
        jax::transparent_hugepages_enabled!().unwrap(),
        transparent_hugepages_enabled().unwrap()
    );
    assert_eq!(
        jax::num_available_amd_gpus!(Some(BigInt::from(1_u8))),
        num_available_amd_gpus(Some(BigInt::from(1_u8)))
    );
    assert_eq!(jax::get_shm_size_in_mb!(), get_shm_size_in_mb());
}
