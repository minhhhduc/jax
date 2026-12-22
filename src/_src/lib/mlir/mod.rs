//! Port of `jax/_src/lib/mlir/__init__.py`.
pub mod dialects;
pub use crate::extend::mlir::{ir, passmanager};

pub const MLIR_PUBLIC_EXPORTS: &[&str] = &["ir", "passmanager", "dialects"];

pub fn has_mlir_export(name: &str) -> bool {
    MLIR_PUBLIC_EXPORTS.contains(&name)
}
