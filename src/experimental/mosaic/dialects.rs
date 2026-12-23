//! Port of `jax/experimental/mosaic/dialects.py`.
pub use crate::extend::mlir::dialects::*;

pub const SOURCE_DIALECT_PROVIDER: &str = "tpu";

pub fn is_registered(name: &str) -> bool {
    crate::extend::mlir::dialects::has_dialect(name)
}
