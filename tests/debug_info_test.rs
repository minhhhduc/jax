//! Port of `jax/tests/debug_info_test.py`.

use jax::_src::linear_util::{DebugInfo, ResultPaths};

#[test]
fn debug_info_stores_traced_for_and_arg_names() {
    let info = DebugInfo::new(
        "jit",
        "f at test.rs:1",
        Some(vec!["x".to_owned(), "y".to_owned()]),
        ResultPaths::Known(std::sync::Arc::from([])),
    );
    assert_eq!(info.traced_for().as_ref(), "jit");
    assert_eq!(info.func_src_info().as_ref(), "f at test.rs:1");
    assert_eq!(
        info.arg_names().map(|a| a.as_ref()),
        Some(&["x".to_owned(), "y".to_owned()][..])
    );
}
