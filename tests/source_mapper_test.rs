//! Port of core cases from `jax/tests/source_mapper_test.py`.
use std::any::Any;
use std::sync::Arc;

use jax::experimental::source_mapper::{
    CompileFn, GenerateDumpFn, HloPass, Pass, SourceMap, SourceMapDump, SourceMapEntry,
    SourceMapperError, all_passes, create_mlir_sourcemap, filter_passes, generate_sourcemaps,
    make_jaxpr_dump, parse_hlo_dump, register_pass,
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

#[test]
fn source_mapper_module_contracts() {
    let old_hlo =
        r#"%x = f32[] parameter(0), metadata={op_name="f" source_file="model.py" source_line=9}"#;
    let old_map = parse_hlo_dump(old_hlo).unwrap();
    assert_eq!(old_map.get("line:0").unwrap().file, "model.py");
    assert_eq!(old_map.get("line:0").unwrap().line, 9);

    let new_hlo = r#"FileNames
1 "model.py"
FileLocations
1 {file_name_id=1 function_name_id=1 line=11 column=3}
StackFrames
1 {file_location_id=1 parent_frame_id=0}
%x = f32[] parameter(0), metadata={stack_frame_id=1}"#;
    assert_eq!(
        parse_hlo_dump(new_hlo).unwrap().get("line:6").unwrap().line,
        11
    );

    let mlir = "#loc1 = loc(\"model.py\":13:5)\n%0 = stablehlo.add %arg0, %arg1 loc(#loc1)";
    assert_eq!(
        create_mlir_sourcemap(mlir)
            .unwrap()
            .get("line:1")
            .unwrap()
            .column,
        5
    );

    assert_eq!(HloPass::StableHlo.name(), "hlo:stable-hlo");
    let jaxpr_dump = make_jaxpr_dump("{ lambda; }", [(0, "model.py", 4, 2)]);
    assert_eq!(jaxpr_dump.pass_name, "jaxpr");
    assert_eq!(jaxpr_dump.source_map.get("line:0").unwrap().line, 4);

    let compile_fn: CompileFn = Arc::new(|_, _, _| Ok(Box::new("generated".to_owned())));
    let generate_dump: GenerateDumpFn = Arc::new(|result: &dyn Any| {
        let generated = result
            .downcast_ref::<String>()
            .ok_or_else(|| SourceMapperError::Callback("unexpected result".into()))?;
        Ok(SourceMapDump {
            source_map: SourceMap::new(),
            generated_code: generated.clone(),
            pass_name: "generator".into(),
        })
    });
    let dumps = generate_sourcemaps([Pass::new("generator", compile_fn, generate_dump)])
        .generate(std::path::Path::new("."), &(), &())
        .unwrap();
    assert_eq!(dumps[0].generated_code, "generated");
}
