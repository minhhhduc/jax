//! Partitioned JIT (`pjit`) specification and staged lowering/compilation
//! (upstream `jax/_src/pjit.py`).

use jaxlib::pjrt_client::PjrtClient;

use crate::_src::compiler::CompilerError;
use crate::_src::core::{CoreIrError, Jaxpr, SourceError, SourceErrorClass};
use crate::_src::stages::{Compiled, Lowered};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Configuration metadata for a partitioned `pjit` computation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PjitOptions {
    pub in_shardings_count: Option<usize>,
    pub out_shardings_count: Option<usize>,
    pub donate_argnums: Vec<usize>,
}

impl PjitOptions {
    /// Validate `donate_argnums` against `num_inputs` and optional sharding counts.
    pub fn validate(&self, num_inputs: usize, num_outputs: usize) -> Result<(), CoreIrError> {
        if let Some(in_count) = self.in_shardings_count
            && in_count != num_inputs
        {
            return Err(value_error(format!(
                "in_shardings length {in_count} does not match input count {num_inputs}"
            )));
        }
        if let Some(out_count) = self.out_shardings_count
            && out_count != num_outputs
        {
            return Err(value_error(format!(
                "out_shardings length {out_count} does not match output count {num_outputs}"
            )));
        }
        for &argnum in &self.donate_argnums {
            if argnum >= num_inputs {
                return Err(value_error(format!(
                    "donate_argnums entry {argnum} out of bounds for {num_inputs} inputs"
                )));
            }
        }
        Ok(())
    }

    /// Return the source donation mask after validating all donated indices.
    pub fn donation_mask(&self, num_inputs: usize) -> Result<Vec<bool>, CoreIrError> {
        let mut donated = vec![false; num_inputs];
        for &argnum in &self.donate_argnums {
            if argnum >= num_inputs {
                return Err(value_error(format!(
                    "donate_argnums entry {argnum} out of bounds for {num_inputs} inputs"
                )));
            }
            donated[argnum] = true;
        }
        Ok(donated)
    }
}

/// Lower a `Jaxpr` under validated [`PjitOptions`] to a [`Lowered`] StableHLO stage.
pub fn pjit_lower(
    module_name: impl Into<String>,
    jaxpr: &Jaxpr,
    options: &PjitOptions,
) -> Result<Lowered, CoreIrError> {
    let num_inputs = jaxpr.invars().read().expect("invars lock poisoned").len()
        + jaxpr
            .constvars()
            .read()
            .expect("constvars lock poisoned")
            .len();
    let num_outputs = jaxpr.outvars().read().expect("outvars lock poisoned").len();
    options.validate(num_inputs, num_outputs)?;
    Lowered::from_jaxpr(module_name, jaxpr)
}

/// Lower and compile a `Jaxpr` under validated [`PjitOptions`] on `client`.
pub fn pjit_compile(
    client: &PjrtClient,
    module_name: impl Into<String>,
    jaxpr: &Jaxpr,
    options: &PjitOptions,
    compile_options: &[u8],
) -> Result<Compiled, CompilerError> {
    let lowered = pjit_lower(module_name, jaxpr, options)?;
    lowered.compile(client, compile_options)
}
