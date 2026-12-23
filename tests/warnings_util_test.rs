//! Port of `jax/tests/warnings_util_test.py`.

use jax::_src::test_warning_util::record_warnings;

#[test]
fn warning_recorder_starts_empty_and_take_clears() {
    let recorder = record_warnings();
    assert!(recorder.warnings().is_empty());
    assert!(recorder.take().is_empty());
}
