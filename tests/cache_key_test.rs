//! Port of core cases from `jax/tests/cache_key_test.py`.
use jax::_src::cache_key::{add_flag_prefixes, clear_flag_prefixes, compute_cache_key, get_flag_prefixes};

#[test]
fn cache_key_flag_prefixes_affect_digest() {
    clear_flag_prefixes();
    let base = compute_cache_key("func @main", "cpu", "");
    add_flag_prefixes(["--xla_cpu_enable"]);
    assert_eq!(get_flag_prefixes(), vec!["--xla_cpu_enable"]);
    let with_prefix = compute_cache_key("func @main", "cpu", "");
    assert_ne!(base, with_prefix);
    clear_flag_prefixes();
    assert_eq!(compute_cache_key("func @main", "cpu", ""), base);
}
