//! Port of core cases from `jax/tests/source_mapper_test.py`.
use jax::experimental::source_mapper::{SourceMap, SourceMapEntry};

#[test]
fn source_map_insert_and_lookup() {
    let mut map = SourceMap::new();
    assert!(map.is_empty());
    map.insert(
        "fn_a",
        SourceMapEntry {
            file: "lib.rs".into(),
            line: 12,
            column: 4,
        },
    );
    assert_eq!(map.len(), 1);
    assert_eq!(map.get("fn_a").unwrap().line, 12);
}
