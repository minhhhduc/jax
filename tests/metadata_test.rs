//! Port of `jax/tests/metadata_test.py`.

use jax::_src::xla_metadata_lib::{filter_nones, update_metadata, XlaMetadata};
use std::collections::BTreeMap;

#[test]
fn xla_metadata_filter_and_update() {
    let mut raw = BTreeMap::new();
    raw.insert("a".to_owned(), Some("1".to_owned()));
    raw.insert("b".to_owned(), None);
    let filtered = filter_nones(raw);
    assert_eq!(filtered.get("a").map(String::as_str), Some("1"));
    assert!(!filtered.contains_key("b"));

    let base: Option<XlaMetadata> = None;
    let mut updates = BTreeMap::new();
    updates.insert("k".to_owned(), Some("v".to_owned()));
    let updated = update_metadata(base.as_ref(), updates).unwrap();
    assert_eq!(updated.val().get("k"), Some(&"v".to_owned()));
}
