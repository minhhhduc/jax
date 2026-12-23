//! Contract coverage for the Python-free FileCheck/MLIR frontend boundary.

use jax::interpreters::mlir::has_mlir_export;
use jaxlib::mlir::{Context, DialectRegistry, Location, Operation, Traceback, Type, Value};
use jaxlib::mlir::_mlir_libs::_jax_mlir_ext::{
    arith_constant, inlined_func_call, register_dialects, TracebackToLocationCache,
};

#[test]
fn filecheck_frontend_exports_and_extension_descriptors() {
    for name in [
        "make_ir_context",
        "module_to_string",
        "merge_mlir_modules",
        "jaxpr_subcomp",
        "lower_fun",
        "lower_jaxpr_to_module",
        "dtype_to_ir_type",
        "aval_to_ir_type",
    ] {
        assert!(has_mlir_export(name), "missing MLIR export: {name}");
    }

    let mut registry = DialectRegistry::default();
    register_dialects(&mut registry, false).unwrap();
    assert_eq!(registry.registered, ["upstream"]);

    let args = vec![Value {
        type_: Type::new("tensor<2x3xf32>"),
        literal: None,
    }];
    assert_eq!(
        inlined_func_call(&Operation::default(), &args, Some(Location::default())),
        args
    );
    assert_eq!(
        arith_constant(42_i64, Type::new("i32")).literal.as_deref(),
        Some("42")
    );
    assert_eq!(
        arith_constant(false, Type::new("i1")).literal.as_deref(),
        Some("false")
    );

    let cache = TracebackToLocationCache::new(
        |_traceback: &Traceback| None::<String>,
        2,
        Some(Context::default()),
    );
    assert_eq!(
        cache.get(&Traceback { spelling: "unknown".into() }),
        Location {
            spelling: "unknown".into()
        }
    );
}
