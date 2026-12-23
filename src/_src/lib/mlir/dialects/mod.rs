//! Port of `jax/_src/lib/mlir/dialects/__init__.py`.

pub use crate::_src::lib as lib;
pub use crate::extend::mlir::dialects::stablehlo as hlo;
pub use crate::extend::mlir::dialects::*;

macro_rules! native_dialect {
    ($name:ident, $namespace:literal) => {
        pub mod $name {
            pub const DIALECT_NAMESPACE: &str = $namespace;
        }
    };
}

native_dialect!(_gpu_ops_gen, "_gpu_ops_gen");
native_dialect!(cf, "cf");
native_dialect!(gpu, "gpu");
native_dialect!(llvm, "llvm");
native_dialect!(mhlo, "mhlo");
native_dialect!(nvgpu, "nvgpu");
native_dialect!(nvvm, "nvvm");

pub const DIALECT_EXPORTS: &[&str] = &[
    "_gpu_ops_gen",
    "arith",
    "builtin",
    "cf",
    "chlo",
    "func",
    "gpu",
    "llvm",
    "math",
    "memref",
    "mhlo",
    "mpmd",
    "nvgpu",
    "nvvm",
    "scf",
    "sparse_tensor",
    "sdy",
    "stablehlo",
    "vector",
    "hlo",
    "lib",
];

pub fn has_dialect_export(name: &str) -> bool {
    DIALECT_EXPORTS.contains(&name)
}
