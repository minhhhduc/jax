use jax::_src::export::serialization_generated::{
    AbstractValueKind, AxisTypeKind, DTypeKind, DisabledSafetyCheckKind, EXPORTED_FIELDS,
    EXPORTED_FLATBUFFER_FILE_IDENTIFIER, GENERATED_TABLES, MemorySpaceKind, RustTreeDefKind,
    ShardingKind, has_generated_table,
};

#[test]
fn generated_export_schema_names_and_discriminants_match_source() {
    assert_eq!(EXPORTED_FLATBUFFER_FILE_IDENTIFIER, "JXEX");
    assert_eq!(GENERATED_TABLES.len(), 11);
    for table in GENERATED_TABLES {
        assert!(has_generated_table(table));
    }
    assert_eq!(RustTreeDefKind::Custom as u8, 5);
    assert_eq!(AbstractValueKind::AbstractToken as u8, 1);
    assert_eq!(DTypeKind::KeyUnsafeRbg as u8, 29);
    assert_eq!(MemorySpaceKind::Any as u8, 3);
    assert_eq!(AxisTypeKind::Manual as u8, 3);
    assert_eq!(ShardingKind::NamedSharding as u8, 2);
    assert_eq!(DisabledSafetyCheckKind::ShapeAssertions as u8, 2);
    assert_eq!(EXPORTED_FIELDS.len(), 27);
    assert_eq!(EXPORTED_FIELDS[0], "serialization_version");
    assert_eq!(EXPORTED_FIELDS[26], "jax_version");
}
