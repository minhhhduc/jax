//! Tests for `jax/extend/mlir`, `jax/extend/pallas`, and `jax/extend/core/primitives`.

use jax::extend::mlir::dialects;
use jax::extend::mlir::ir::MlirModule;
use jax::extend::mlir::passmanager::PassManager;

#[test]
fn extend_mlir_ir_passmanager_and_dialects() {
    let m = MlirModule::parse("module {}").unwrap();
    assert_eq!(m.text, "module {}");
    assert!(MlirModule::parse("   ").is_err());

    let pm = PassManager::parse("builtin.module(canonicalize)").unwrap();
    assert_eq!(pm.pipeline, "builtin.module(canonicalize)");
    assert!(PassManager::parse("").is_err());

    assert_eq!(dialects::arith::DIALECT_NAMESPACE, "arith");
    assert_eq!(dialects::stablehlo::DIALECT_NAMESPACE, "stablehlo");
    assert_eq!(dialects::sdy::DIALECT_NAMESPACE, "sdy");
    assert_eq!(dialects::sparse_tensor::DIALECT_NAMESPACE, "sparse_tensor");
    assert_eq!(dialects::mpmd::DIALECT_NAMESPACE, "mpmd");
    assert_eq!(dialects::vector::DIALECT_NAMESPACE, "vector");
}
