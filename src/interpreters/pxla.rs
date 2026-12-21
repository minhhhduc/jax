//! Public `jax.interpreters.pxla` facade.

pub use crate::_src::compiler::{CompileOptions, CompilerError, CompilerOptionsContract};
pub use crate::_src::interpreters::pxla::*;
pub use crate::_src::op_shardings::op_sharding_to_indices;

use crate::_src::core::{AbstractValueRef, CoreIrError};
use crate::_src::deprecations::{
    AttributeLookupError, DeprecatedAttribute, DeprecationLookup, deprecation_getattr,
};

/// Frontend-only compile options assembled before the opaque PJRT handoff.
#[derive(Clone, Debug, PartialEq)]
pub struct PxlaCompileOptions {
    pub compiler_options: CompilerOptionsContract,
    pub parameter_is_tupled_arguments: bool,
    pub allow_spmd_sharding_propagation_to_parameters: Vec<bool>,
    pub allow_spmd_sharding_propagation_to_output: Vec<bool>,
}

/// Rust contract for `pxla.create_compile_options`.
pub fn create_compile_options(
    num_partitions: usize,
    tuple_args: bool,
    allow_prop_to_inputs: &[bool],
    allow_prop_to_outputs: &[bool],
    compiler_options: CompilerOptionsContract,
) -> Result<PxlaCompileOptions, CompilerError> {
    if compiler_options.topology.num_replicas() != 1
        || compiler_options.topology.num_partitions() != num_partitions
    {
        return Err(CompilerError::Lowering(CoreIrError::ValueError {
            message: "compiler options topology does not match pxla device assignment".to_owned(),
        }));
    }
    Ok(PxlaCompileOptions {
        compiler_options,
        parameter_is_tupled_arguments: tuple_args,
        allow_spmd_sharding_propagation_to_parameters: allow_prop_to_inputs.to_vec(),
        allow_spmd_sharding_propagation_to_output: allow_prop_to_outputs.to_vec(),
    })
}

/// Contract-only result-handler metadata; buffer materialization stays in PJRT.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResultsHandlerContract {
    pub output_count: usize,
    pub sharding_count: usize,
    pub committed: bool,
}

pub fn global_avals_to_results_handler(
    global_out_avals: &[AbstractValueRef],
    shardings_len: usize,
    committed: bool,
) -> Result<ResultsHandlerContract, CoreIrError> {
    if global_out_avals.len() != shardings_len {
        return Err(CoreIrError::ValueError {
            message: format!(
                "global_out_avals and shardings must have equal lengths; got {} and {shardings_len}",
                global_out_avals.len()
            ),
        });
    }
    Ok(ResultsHandlerContract {
        output_count: global_out_avals.len(),
        sharding_count: shardings_len,
        committed,
    })
}

/// StableHLO-backed replacement for the deprecated `MeshComputation` holder.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeshComputation {
    name: String,
    stablehlo: String,
}

impl MeshComputation {
    pub fn new(name: impl Into<String>, stablehlo: impl Into<String>) -> Result<Self, CoreIrError> {
        let name = name.into();
        let stablehlo = stablehlo.into();
        if name.is_empty() {
            return Err(CoreIrError::ValueError {
                message: "MeshComputation name must not be empty".to_owned(),
            });
        }
        crate::_src::compiler::validate_stablehlo_text(&stablehlo).map_err(|error| {
            CoreIrError::ValueError {
                message: error.to_string(),
            }
        })?;
        Ok(Self { name, stablehlo })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn stablehlo(&self) -> &str {
        &self.stablehlo
    }

    pub fn compile(&self) -> Result<crate::_src::interpreters::pxla::MeshExecutable, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "jax.interpreters.pxla.MeshComputation PJRT compile",
        })
    }
}

/// Source deprecation table, exposed through the explicit Rust lookup API.
pub fn deprecation_lookup() -> DeprecationLookup<&'static str> {
    deprecation_getattr(
        "jax.interpreters.pxla",
        [
            (
                "MeshComputation".to_owned(),
                DeprecatedAttribute::warning(
                    "jax.interpreters.pxla.MeshComputation is deprecated as of JAX v0.8.2.",
                    "MeshComputation",
                ),
            ),
            (
                "global_avals_to_results_handler".to_owned(),
                DeprecatedAttribute::warning(
                    "jax.interpreters.pxla.global_avals_to_results_handler is deprecated as of JAX v0.8.2.",
                    "global_avals_to_results_handler",
                ),
            ),
            (
                "thread_resources".to_owned(),
                DeprecatedAttribute::warning(
                    "jax.interpreters.pxla.thread_resources is deprecated as of JAX v0.8.2. Please switch to `with jax.set_mesh(mesh)` instead of `with mesh:` and then use `jax.sharding.get_abstract_mesh()` to get the current mesh.",
                    "thread_resources",
                ),
            ),
        ],
    )
}

pub fn __getattr__(name: &str) -> Result<std::sync::Arc<&'static str>, AttributeLookupError> {
    deprecation_lookup().get(name)
}

/// Names explicitly exported or resolved by `jax/interpreters/pxla.py`.
pub const PXLA_PUBLIC_EXPORTS: &[&str] = &[
    "create_compile_options",
    "MeshComputation",
    "global_avals_to_results_handler",
    "op_sharding_to_indices",
    "thread_resources",
    "__getattr__",
];

#[allow(non_upper_case_globals)]
pub const thread_resources: &str = "thread_resources";

pub fn has_pxla_export(name: &str) -> bool {
    PXLA_PUBLIC_EXPORTS.contains(&name)
}
