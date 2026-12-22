use std::any::Any;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use jax::experimental::roofline::RooflineResult;
use jax::experimental::source_mapper::{
    create_mlir_sourcemap, generate_sourcemaps, make_jaxpr_dump, parse_hlo_dump, CompileFn,
    GenerateDumpFn, Pass, SourceMap, SourceMapDump, SourceMapperError,
};

fn dump_from_string(result: &dyn Any) -> Result<SourceMapDump, SourceMapperError> {
    let code = result
        .downcast_ref::<String>()
        .ok_or_else(|| SourceMapperError::Callback("expected string result".into()))?;
    Ok(SourceMapDump {
        source_map: SourceMap::new(),
        generated_code: code.clone(),
        pass_name: "batch".into(),
    })
}

#[test]
fn source_mapper_uses_python_line_indices_and_compiles_shared_pass_once() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for_compile = Arc::clone(&calls);
    let compile: CompileFn = Arc::new(move |_, _, _| {
        calls_for_compile.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new("compiled".to_owned()))
    });
    let dump: GenerateDumpFn = Arc::new(dump_from_string);
    let passes = [
        Pass::new("pass-a", Arc::clone(&compile), Arc::clone(&dump)),
        Pass::new("pass-b", compile, dump),
    ];
    let generated = generate_sourcemaps(passes)
        .generate(std::path::Path::new("."), &(), &())
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(generated.len(), 2);

    let hlo = r#"%x = f32[] parameter(0), metadata={op_name="f" source_file="model.py" source_line=9}"#;
    assert_eq!(parse_hlo_dump(hlo).unwrap().get("line:0").unwrap().line, 8);
    let mlir = "#loc1 = loc(\"model.py\":13:5)\n%0 loc(#loc1)";
    assert_eq!(create_mlir_sourcemap(mlir).unwrap().get("line:1").unwrap().line, 12);
    assert_eq!(
        make_jaxpr_dump("{ lambda; }", [(0, "model.py", 4, 2)])
            .source_map
            .get("line:0")
            .unwrap()
            .line,
        3
    );
}

#[test]
fn roofline_scaling_matches_python_left_and_right_multiplication() {
    let result = RooflineResult {
        flops: 10,
        hbm_bytes: 20,
        ..Default::default()
    };
    let left = 2.0 * result.clone();
    let right = result * 2.0;
    assert_eq!(left, right);
    assert_eq!(left.flops, 20);
    assert_eq!(left.hbm_bytes, 40);
}
