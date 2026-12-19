//! Public `jax.extend.lowering` namespace re-exporting `jax._src.interpreters.mlir`.

pub use crate::_src::interpreters::mlir::{
    aval_to_ir_type, dtype_to_ir_type, lower_jaxpr_to_stablehlo,
};
