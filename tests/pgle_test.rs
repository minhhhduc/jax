//! Port of `jax/tests/pgle_test.py`.

use jax::_src::profiler::ProfileOptions;

#[test]
fn pgle_profile_options_default_exists() {
    let _ = ProfileOptions::default();
}
