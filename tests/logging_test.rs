//! Port of `jax/tests/logging_test.py`.

use jax::_src::logging_config::{
    debug_log_modules, disable_all_debug_logging, enable_debug_logging, logger_level,
    update_debug_log_modules, update_logging_level_global, LogLevel,
};

#[test]
fn logging_debug_modules_and_global_level() {
    disable_all_debug_logging();
    enable_debug_logging("jax._src.compiler");
    assert_eq!(logger_level("jax._src.compiler"), LogLevel::Debug);
    update_debug_log_modules(Some("jax._src.pjit,jax._src.interpreters"));
    let mods = debug_log_modules();
    assert!(mods.iter().any(|m| m == "jax._src.pjit"));
    let _ = update_logging_level_global(Some("INFO"));
    disable_all_debug_logging();
}
