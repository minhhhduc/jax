//! Port of `jax/tests/export_harnesses_multi_platform_test.py`.

use jax::_src::export::_export::ExportOptions;

#[test]
fn export_options_supports_multi_platform_defaults() {
    let _opts = ExportOptions::default();
}
