use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, UNIX_EPOCH};

use jax::_src::logging_config::{
    self, CppMinLogLevelProvider, LogLevel, LogRecord, LoggingConfigError,
};

static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

fn install_provider(calls: Arc<Mutex<Vec<i32>>>) {
    let provider: CppMinLogLevelProvider = Arc::new(move |level| {
        calls.lock().unwrap().push(level);
        Ok(())
    });
    logging_config::set_cpp_min_log_level_provider(Some(provider));
}

fn reset() {
    logging_config::update_debug_log_modules(None);
    let _ = logging_config::update_logging_level_global(None);
    logging_config::set_output_sink(None);
    logging_config::set_cpp_min_log_level_provider(None);
}

#[test]
fn level_aliases_and_invalid_names_match_source_maps() {
    let _guard = test_lock();
    assert_eq!(LogLevel::from_name("CRITICAL"), Some(LogLevel::Critical));
    assert_eq!(LogLevel::from_name("FATAL"), Some(LogLevel::Critical));
    assert_eq!(LogLevel::from_name("WARN"), Some(LogLevel::Warning));
    assert_eq!(LogLevel::from_name("WARNING"), Some(LogLevel::Warning));
    assert_eq!(LogLevel::from_name("NOTSET"), Some(LogLevel::NotSet));
    assert_eq!(LogLevel::from_name("info"), None);
    assert_eq!(
        logging_config::_set_cpp_min_log_level(Some("wat")),
        Err(LoggingConfigError::InvalidLevel("wat".to_owned()))
    );
    reset();
}

#[test]
fn cpp_mapping_skips_none_and_notset_and_reports_missing_provider() {
    let _guard = test_lock();
    reset();
    assert_eq!(logging_config::_set_cpp_min_log_level(None), Ok(()));
    assert_eq!(
        logging_config::_set_cpp_min_log_level(Some("NOTSET")),
        Ok(())
    );
    assert_eq!(
        logging_config::_set_cpp_min_log_level(Some("INFO")),
        Err(LoggingConfigError::NativeProviderUnavailable { level: 0 })
    );
    reset();
}

#[test]
fn global_update_records_levels_after_set_and_replaces_handlers() {
    let _guard = test_lock();
    reset();
    let calls = Arc::new(Mutex::new(Vec::new()));
    install_provider(Arc::clone(&calls));
    logging_config::update_logging_level_global(Some("INFO")).unwrap();
    assert_eq!(logging_config::logger_level("jax"), LogLevel::Info);
    assert_eq!(logging_config::logger_level("jaxlib"), LogLevel::Info);
    assert_eq!(logging_config::logger_handler_count("jax"), 1);
    assert_eq!(logging_config::logger_handler_count("jaxlib"), 1);
    logging_config::update_logging_level_global(None).unwrap();
    assert_eq!(logging_config::logger_level("jax"), LogLevel::Info);
    assert_eq!(logging_config::logger_handler_count("jax"), 0);
    assert_eq!(*calls.lock().unwrap(), vec![0]);
    reset();
}

#[test]
fn debug_module_duplicates_preserve_python_handler_identity_and_restore_quirk() {
    let _guard = test_lock();
    reset();
    logging_config::update_debug_log_modules(Some("jax._src.foo,jax._src.foo"));
    assert_eq!(
        logging_config::debug_log_modules(),
        vec!["jax._src.foo", "jax._src.foo"]
    );
    assert_eq!(logging_config::logger_handler_count("jax._src.foo"), 1);
    assert_eq!(
        logging_config::logger_level("jax._src.foo"),
        LogLevel::Debug
    );
    logging_config::disable_all_debug_logging();
    // The second identical tuple observes DEBUG as its saved level, exactly
    // like Python's repeated addHandler/setLevel sequence.
    assert_eq!(
        logging_config::logger_level("jax._src.foo"),
        LogLevel::Debug
    );
    reset();
}

#[test]
fn debug_filter_avoids_duplicate_output_at_global_debug_level() {
    let _guard = test_lock();
    reset();
    let calls = Arc::new(Mutex::new(Vec::new()));
    install_provider(Arc::clone(&calls));
    let output = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured = Arc::clone(&output);
    logging_config::set_output_sink(Some(Arc::new(move |record| {
        captured
            .lock()
            .unwrap()
            .push(logging_config::format_record(record));
    })));

    logging_config::update_logging_level_global(Some("INFO")).unwrap();
    logging_config::update_debug_log_modules(Some("jax._src.foo"));
    assert_eq!(
        logging_config::emit_log("jax._src.foo", LogLevel::Debug, 7, "debug info"),
        2
    );
    assert_eq!(output.lock().unwrap().len(), 2);

    output.lock().unwrap().clear();
    logging_config::update_logging_level_global(Some("DEBUG")).unwrap();
    assert_eq!(
        logging_config::emit_log("jax._src.foo", LogLevel::Debug, 8, "debug debug"),
        1
    );
    assert_eq!(output.lock().unwrap().len(), 1);
    reset();
}

#[test]
fn formatter_preserves_source_field_order_and_timestamp_shape() {
    let record = LogRecord {
        level: LogLevel::Debug,
        logger_name: "jax._src.foo".to_owned(),
        line: 17,
        message: "hello".to_owned(),
        timestamp: UNIX_EPOCH + Duration::from_millis(1_234),
    };
    assert_eq!(
        logging_config::format_record(&record),
        "DEBUG:1970-01-01 00:00:01,234:jax._src.foo:17: hello"
    );
}

#[test]
fn macros_share_function_core_and_evaluate_arguments_once() {
    let _guard = test_lock();
    reset();
    let calls = Arc::new(Mutex::new(Vec::new()));
    install_provider(Arc::clone(&calls));
    let mut level_evaluations = 0;
    let mut level = || {
        level_evaluations += 1;
        Some("WARNING")
    };
    jax::update_logging_level_global!(level()).unwrap();
    assert_eq!(level_evaluations, 1);

    let mut modules_evaluations = 0;
    let mut modules = || {
        modules_evaluations += 1;
        Some("jax._src.foo")
    };
    jax::update_debug_log_modules!(modules());
    assert_eq!(modules_evaluations, 1);
    reset();
}
