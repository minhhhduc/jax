//! Port of core cases from `jax/tests/source_mapper_test.py`.
use std::any::Any;
use std::sync::Arc;

use jax::experimental::source_mapper::{
    CompileFn, GenerateDumpFn, Pass, SourceMap, SourceMapDump, SourceMapEntry, SourceMapperError,
    all_passes, filter_passes, register_pass,
};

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

#[test]
fn source_mapper_pass_registry_preserves_callbacks_and_rejects_duplicates() {
    let compile_fn: CompileFn = Arc::new(|_, _, _| Ok(Box::new("compiled".to_owned())));
    let generate_dump: GenerateDumpFn = Arc::new(|result: &dyn Any| {
        let code = result
            .downcast_ref::<String>()
            .ok_or_else(|| SourceMapperError::Callback("unexpected compile result".into()))?;
        Ok(SourceMapDump {
            source_map: SourceMap::new(),
            generated_code: code.clone(),
            pass_name: "contract-pass".into(),
        })
    });
    let pass = Pass::new("contract-pass", compile_fn, generate_dump);
    register_pass(pass.clone()).unwrap();
    assert_eq!(all_passes().last().unwrap().name(), "contract-pass");
    assert_eq!(filter_passes("contract").len(), 1);
    let duplicate = register_pass(pass).unwrap_err();
    assert_eq!(
        duplicate,
        SourceMapperError::DuplicatePass("contract-pass".into())
    );

    let registered_passes = all_passes();
    let registered = registered_passes.last().unwrap();
    let compiled = (registered.compile_fn())(std::path::Path::new("."), &(), &()).unwrap();
    let dump = (registered.generate_dump())(compiled.as_ref()).unwrap();
    assert_eq!(dump.generated_code, "compiled");
}
