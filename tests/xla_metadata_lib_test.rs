use std::collections::BTreeMap;

use jax::_src::xla_metadata_lib::{XlaMetadata, filter_nones, update_metadata};

#[test]
fn xla_metadata_filter_update_and_hash() {
    let mut raw = BTreeMap::new();
    raw.insert("a".to_owned(), Some("1".to_owned()));
    raw.insert("b".to_owned(), None);
    let filtered = filter_nones(raw);
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered.get("a").map(String::as_str), Some("1"));

    let empty = update_metadata(None, BTreeMap::new());
    assert!(empty.is_none());

    let mut updates = BTreeMap::new();
    updates.insert("k1".to_owned(), Some("v1".to_owned()));
    updates.insert("k2".to_owned(), Some("v2".to_owned()));
    let meta = update_metadata(None, updates).unwrap();
    assert_eq!(meta.val().len(), 2);

    let mut remove_k1 = BTreeMap::new();
    remove_k1.insert("k1".to_owned(), None);
    let updated = update_metadata(Some(&meta), remove_k1).unwrap();
    assert!(!updated.val().contains_key("k1"));
    assert_eq!(updated.val().get("k2").map(String::as_str), Some("v2"));

    let same = XlaMetadata::new(updated.val().clone());
    assert_eq!(updated, same);
    assert_eq!(updated.cached_hash(), same.cached_hash());
}
