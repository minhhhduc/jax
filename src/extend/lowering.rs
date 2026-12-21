//! Public `jax.extend.lowering` namespace re-exporting `jax._src.interpreters.mlir`.

use crate::extend::mlir::Context;

pub use crate::_src::interpreters::mlir::{
    aval_to_ir_type, dtype_to_ir_type, lower_jaxpr_to_stablehlo,
};

/// The source context is the same MLIR handle used by the public IR facade.
pub type JaxIrContext = Context;

/// Per-rule lowering metadata carried to a native lowering provider.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LoweringRuleContext {
    pub platforms: Vec<String>,
}

/// Dialects registered by JAX before extension lowering begins.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DialectRegistry {
    names: &'static [&'static str],
}

impl DialectRegistry {
    pub const fn names(self) -> &'static [&'static str] {
        self.names
    }

    pub fn contains(self, name: &str) -> bool {
        self.names.contains(&name)
    }
}

pub const UPSTREAM_DIALECTS: DialectRegistry = DialectRegistry {
    names: &[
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
    ],
};

#[allow(non_upper_case_globals)]
pub const upstream_dialects: DialectRegistry = UPSTREAM_DIALECTS;

pub const LOWERING_PUBLIC_EXPORTS: &[&str] = &[
    "JaxIrContext",
    "LoweringRuleContext",
    "upstream_dialects",
    "aval_to_ir_type",
    "dtype_to_ir_type",
    "lower_jaxpr_to_stablehlo",
];
