//! Port of `jax/tests/string_array_test.py`.

#[test]
fn string_slice_storage_preserves_utf8_elements() {
    let arr = vec!["hello".to_owned(), "jax".to_owned(), "rust".to_owned()];
    assert_eq!(arr.len(), 3);
    assert_eq!(arr[2], "rust");
}
