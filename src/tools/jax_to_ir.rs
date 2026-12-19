//! Port of `jax/tools/jax_to_ir.py` (StableHLO IR export helper).

use crate::_src::core::{CoreIrError, Jaxpr};
use crate::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;

/// Lower a [`Jaxpr`] to textual StableHLO IR for tool export (source `jax_to_ir`).
pub fn jax_to_stablehlo(module_name: &str, jaxpr: &Jaxpr) -> Result<String, CoreIrError> {
    lower_jaxpr_to_stablehlo(module_name, jaxpr)
}
