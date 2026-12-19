//! Port of `jax/tests/jax_jit_test.py`.

use jax::_src::cache_key::{add_flag_prefixes, clear_flag_prefixes, get_flag_prefixes};

#[test]
fn cache_key_flag_prefixes_register_and_clear() {
    clear_flag_prefixes();
    add_flag_prefixes(["jax_enable_x64"]);
    assert!(get_flag_prefixes().iter().any(|p| p == "jax_enable_x64"));
    clear_flag_prefixes();
    assert!(get_flag_prefixes().is_empty());
}
