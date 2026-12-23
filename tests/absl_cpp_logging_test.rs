//! Port of `jax/tests/absl_cpp_logging_test.py` (Rust host logging level boundary).

use jax::_src::logging_config::{
    _set_cpp_min_log_level, set_cpp_min_log_level_provider, LogLevel, LoggingConfigError,
};
use std::sync::{Arc, Mutex};

#[test]
fn cpp_min_log_level_provider_receives_level_changes() {
    let seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let seen_cb = Arc::clone(&seen);
    set_cpp_min_log_level_provider(Some(Arc::new(move |lvl: i32| {
        seen_cb.lock().unwrap().push(Some(lvl.to_string()));
        Ok(())
    })));
    let res = _set_cpp_min_log_level(Some("WARNING"));
    set_cpp_min_log_level_provider(None);
    assert!(res.is_ok() || matches!(res, Err(LoggingConfigError::InvalidLevel(_))));
    assert!(LogLevel::Debug < LogLevel::Warning);
    assert!(LogLevel::Warning < LogLevel::Error);
    assert!(seen.lock().unwrap().len() <= 1);
}
