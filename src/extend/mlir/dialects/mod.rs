//! Port of `jax/extend/mlir/dialects/__init__.py`.

pub mod arith;
pub mod builtin;
pub mod chlo;
pub mod func;
pub mod math;
pub mod memref;
pub mod mpmd;
pub mod scf;
pub mod sdy;
pub mod sparse_tensor;
pub mod stablehlo;
pub mod vector;

pub const DIALECTS: &[&str] = &[
    "arith",
    "builtin",
    "chlo",
    "func",
    "math",
    "memref",
    "mpmd",
    "scf",
    "sdy",
    "sparse_tensor",
    "stablehlo",
    "vector",
];

pub fn has_dialect(name: &str) -> bool {
    DIALECTS.contains(&name)
}
