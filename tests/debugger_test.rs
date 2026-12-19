//! Port of core cases from `jax/tests/debugger_test.py`.
use jax::_src::debugger::cli_debugger::DEBUGGER_NAME as CLI;
use jax::_src::debugger::colab_debugger::DEBUGGER_NAME as COLAB;
use jax::_src::debugger::web_debugger::DEBUGGER_NAME as WEB;

#[test]
fn debugger_backend_names_are_distinct() {
    assert_ne!(CLI, COLAB);
    assert_ne!(CLI, WEB);
    assert_ne!(COLAB, WEB);
}
