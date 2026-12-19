//! Port of `jax/tests/xla_metadata_test.py`.

use jax::_src::xla_metadata::{clear_xla_metadata, current_xla_metadata, set_xla_metadata};
use std::collections::BTreeMap;

#[test]
fn xla_metadata_guard_scopes_and_restores_state() {
    let _clear = clear_xla_metadata();
    assert!(current_xla_metadata().is_none());

    let mut updates = BTreeMap::new();
    updates.insert("foo".to_owned(), Some("bar".to_owned()));
    {
        let _guard = set_xla_metadata(updates);
        let cur = current_xla_metadata().unwrap();
        assert_eq!(cur.val().get("foo"), Some(&"bar".to_owned()));
    }
    assert!(current_xla_metadata().is_none());
}
