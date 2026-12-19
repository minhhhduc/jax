//! Port of `jax/tests/export_back_compat_test.py`.

use jax::_src::export::_export::ExportOptions;

#[test]
fn export_options_default_is_constructible() {
    let _opts = ExportOptions::default();
}
