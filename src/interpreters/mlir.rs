//! Public `jax.interpreters.mlir` facade.

pub use crate::_src::interpreters::mlir::*;

/// Names explicitly exported by `jax/interpreters/mlir.py`.
///
/// The Rust implementation uses textual StableHLO at this boundary; the
/// upstream nanobind MLIR objects remain native-provider details.
pub const MLIR_PUBLIC_EXPORTS: &[&str] = &[
    "AxisContext",
    "ConstantHandler",
    "DEVICE_TO_DEVICE_TYPE",
    "LoweringParameters",
    "LoweringResult",
    "LoweringRule",
    "LoweringRuleContext",
    "ModuleContext",
    "RECV_FROM_HOST_TYPE",
    "SEND_TO_HOST_TYPE",
    "ShapePolyLoweringState",
    "Token",
    "TokenSet",
    "Value",
    "call_lowering",
    "_lowerings",
    "_platform_specific_lowerings",
    "aval_to_ir_type",
    "aval_to_ir_types",
    "core_call_lowering",
    "dense_int_array",
    "dense_int_elements",
    "dtype_to_ir_type",
    "flatten_ir_types",
    "flatten_ir_values",
    "ir_tree_registry",
    "i32_attr",
    "i64_attr",
    "ir",
    "ir_attribute",
    "ir_constant",
    "ir_constants",
    "ir_type_handlers",
    "jaxpr_subcomp",
    "lower_fun",
    "lower_jaxpr_to_fun",
    "lower_jaxpr_to_module",
    "make_ir_context",
    "merge_mlir_modules",
    "module_to_bytecode",
    "module_to_string",
    "register_constant_handler",
    "register_lowering",
    "shape_tensor",
    "token_type",
    "unflatten_ir_values_like_types",
    "Mesh",
    "MeshAxisName",
    "SPMDAxisContext",
    "ShardingContext",
    "lowerable_effects",
    "emit_python_callback",
];

pub fn has_mlir_export(name: &str) -> bool {
    MLIR_PUBLIC_EXPORTS.contains(&name)
}
